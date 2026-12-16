# Copyright © 2026 IPSupport LLC

"""DFlash and DFlash 2 block drafters for speculative decoding.

DFlash (z-lab, arXiv 2602.06036): a few attention layers read the target
model's hidden states from some of its layers as context and, from the last
committed token followed by mask tokens, propose a block of tokens in one
pass. DFlash 2 adds a grouped dynamic causal convolution around each layer's
attention and MLP, and picks each proposed token from the top-k of its
position with a score for the pair it forms with the token before it.

The drafter has no embedding or output head of its own: ``bind`` takes the
target model's. Reference implementation: github.com/z-lab/dflash (MIT).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import mlx.core as mx
import mlx.nn as nn

from .base import BaseModelArgs, create_causal_mask
from .cache import KVCache, RotatingKVCache
from .rope_utils import initialize_rope


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    rms_norm_eps: float
    max_position_embeddings: int
    dflash_config: Dict[str, Any] = field(default_factory=dict)
    rope_theta: Optional[float] = None
    rope_parameters: Optional[Dict[str, Any]] = None
    rope_scaling: Optional[Dict[str, Any]] = None
    layer_types: Optional[List[str]] = None
    sliding_window: Optional[int] = None
    is_causal: Optional[bool] = None
    block_size: Optional[int] = None
    num_target_layers: Optional[int] = None
    architectures: Optional[List[str]] = None

    def __post_init__(self):
        if isinstance(self.dflash_config, str):
            import ast

            self.dflash_config = ast.literal_eval(self.dflash_config)
        d = self.dflash_config
        rope = self.rope_parameters or self.rope_scaling or {}
        if self.rope_theta is None:
            self.rope_theta = float(rope.get("rope_theta", 10000.0))
        if rope.get("rope_type", "default") == "default":
            rope = None
        self.rope_scaling = rope
        if not self.layer_types:
            self.layer_types = ["full_attention"] * self.num_hidden_layers
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types must name every draft layer")
        if "sliding_attention" in self.layer_types and not self.sliding_window:
            raise ValueError("sliding_attention layers need sliding_window")
        self.block_size = int(d.get("block_size", self.block_size or 16))
        self.target_layer_ids = tuple(d["target_layer_ids"])
        self.mask_token_id = int(d["mask_token_id"])
        self.final_logit_softcapping = d.get("final_logit_softcapping")
        self.input_embedding_scale = float(d.get("input_embedding_scale", 1.0))
        self.output_multiplier = float(d.get("output_multiplier", 1.0))
        self.conv_kernel_size = int(d.get("conv_kernel_size", 0))
        self.conv_group_size = int(d.get("conv_group_size", 0))
        self.selector_rank = int(d.get("selector_rank", 0))
        self.selector_top_k = int(d.get("selector_top_k", 0))
        self.version = 2 if "DFlash2DraftModel" in (self.architectures or ()) else 1


class Attention(nn.Module):
    """Queries from the proposed block; keys and values from the target's
    context (cached) followed by the block's own."""

    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        dim, hd = args.hidden_size, args.head_dim
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.scale = hd**-0.5
        self.window = (
            args.sliding_window
            if args.layer_types[layer_idx] == "sliding_attention"
            else None
        )
        # A sliding layer is causal over the block unless the config says.
        self.causal = (
            (self.window is not None) if args.is_causal is None else args.is_causal
        )
        self.q_proj = nn.Linear(dim, self.n_heads * hd, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * hd, bias=False)
        self.o_proj = nn.Linear(self.n_heads * hd, dim, bias=False)
        self.q_norm = nn.RMSNorm(hd, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(hd, eps=args.rms_norm_eps)

    def _heads(self, x, n, norm=None):
        B, L, _ = x.shape
        x = x.reshape(B, L, n, -1)
        if norm is not None:
            x = norm(x)
        return x.transpose(0, 2, 1, 3)

    def __call__(self, x, ctx, rope, cache):
        B, L, _ = x.shape
        S = ctx.shape[1]
        if self.window is not None and S > self.window - 1:
            # Older context than the window never reaches the block.
            skip = S - (self.window - 1)
            ctx = ctx[:, skip:]
            S -= skip
            cache.offset += skip
        start = cache.offset
        q = self._heads(self.q_proj(x), self.n_heads, self.q_norm)
        ck = self._heads(self.k_proj(ctx), self.n_kv_heads, self.k_norm)
        cv = self._heads(self.v_proj(ctx), self.n_kv_heads)
        bk = self._heads(self.k_proj(x), self.n_kv_heads, self.k_norm)
        bv = self._heads(self.v_proj(x), self.n_kv_heads)
        q = rope(q, offset=start + S)
        ck = rope(ck, offset=start)
        bk = rope(bk, offset=start + S)
        keys, values = cache.update_and_fetch(ck, cv)
        n_ctx = keys.shape[2]
        keys = mx.concatenate([keys, bk], axis=2)
        values = mx.concatenate([values, bv], axis=2)
        mask = None
        if self.window is not None:
            qpos = n_ctx + mx.arange(L)[:, None]
            kpos = mx.arange(n_ctx + L)[None]
            in_block = kpos >= n_ctx
            if self.causal:
                in_block = in_block & (kpos <= qpos)
            mask = ((kpos < n_ctx) & (qpos - kpos < self.window)) | in_block
        elif self.causal:
            mask = create_causal_mask(L, offset=n_ctx)
        out = mx.fast.scaled_dot_product_attention(
            q, keys, values, scale=self.scale, mask=mask
        )
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))


class MLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


def _causal_group_conv(x, dynamic, base, group):
    """Per channel group, a causal convolution over the block positions with
    the base kernel plus a kernel predicted per position (`dynamic`)."""
    B, L, D = x.shape
    G = D // group
    K = base.shape[0]
    xs = x.reshape(B, L, G, group)
    dynamic = dynamic.reshape(B, L, K, G, 1)
    out = mx.zeros_like(xs)
    for t in range(K):
        shifted = xs if t == 0 else mx.pad(xs[:, :-t], [(0, 0), (t, 0), (0, 0), (0, 0)])
        weight = base[t].reshape(1, 1, G, group).astype(x.dtype) + dynamic[:, :, t]
        out = out + weight * shifted
    return out.reshape(B, L, D)


_CONVS = {}


def _conv(group):
    if group not in _CONVS:
        _CONVS[group] = mx.compile(
            lambda x, dynamic, base: _causal_group_conv(x, dynamic, base, group)
        )
    return _CONVS[group]


class DynamicConv(nn.Module):
    def __init__(self, dim, kernel_size, group):
        super().__init__()
        self.kernel_size = kernel_size
        self.group = group
        self.base_kernel = mx.zeros((2, kernel_size, dim))
        self.kernel_projection = nn.Linear(
            dim, 2 * kernel_size * (dim // group), bias=False
        )

    def before(self, x):
        """`x` convolved, and the kernels for `after`."""
        G = x.shape[-1] // self.group
        k = self.kernel_projection(x).reshape(*x.shape[:-1], 2, self.kernel_size, G)
        conv = _conv(self.group)
        return conv(x, k[..., 0, :, :], self.base_kernel[0]), k[..., 1, :, :]

    def after(self, y, kernels):
        return _conv(self.group)(y, kernels, self.base_kernel[1])


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(args, layer_idx)
        self.mlp = MLP(args.hidden_size, args.intermediate_size)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )
        if args.version == 2:
            self.attention_conv = DynamicConv(
                args.hidden_size, args.conv_kernel_size, args.conv_group_size
            )
            self.mlp_conv = DynamicConv(
                args.hidden_size, args.conv_kernel_size, args.conv_group_size
            )

    def __call__(self, x, ctx, rope, cache):
        if "attention_conv" not in self:
            h = x + self.self_attn(self.input_layernorm(x), ctx, rope, cache)
            return h + self.mlp(self.post_attention_layernorm(h))
        y, k = self.attention_conv.before(self.input_layernorm(x))
        x = x + self.attention_conv.after(self.self_attn(y, ctx, rope, cache), k)
        y, k = self.mlp_conv.before(self.post_attention_layernorm(x))
        return x + self.mlp_conv.after(self.mlp(y), k)


class CandidateSelector(nn.Module):
    """Left to right, each position's token out of its top-k: its logit
    plus a low-rank score for the pair (previous token, this token) that
    depends on the position's hidden state."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.top_k = args.selector_top_k
        self.predecessor_codebook = nn.Embedding(args.vocab_size, args.selector_rank)
        self.successor_codebook = nn.Embedding(args.vocab_size, args.selector_rank)
        self.hidden_projection = nn.Linear(
            args.hidden_size, args.selector_rank, bias=False
        )

    def __call__(self, hidden, logits, first):
        # Many small steps in a row: compiled once per block length.
        if "_select" not in self.__dict__:
            self.__dict__["_select"] = mx.compile(self._select)
        return self._select(hidden, logits, first)

    def _select(self, hidden, logits, first):
        cand = mx.argpartition(logits, -self.top_k, axis=-1)[..., -self.top_k :]
        unary = mx.take_along_axis(logits, cand, axis=-1).astype(mx.float32)
        h = self.hidden_projection(hidden)
        succ = self.successor_codebook(cand)  # [B, L, k, R]
        prev = first
        picks = []
        for i in range(hidden.shape[1]):
            pair = (self.predecessor_codebook(prev) * h[:, i])[:, None] * succ[:, i]
            score = unary[:, i] + pair.sum(axis=-1).astype(mx.float32)
            prev = mx.take_along_axis(
                cand[:, i], mx.argmax(score, axis=-1)[:, None], axis=-1
            )[:, 0]
            picks.append(prev)
        return mx.stack(picks, axis=1)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        D = args.hidden_size
        self.fc = nn.Linear(len(args.target_layer_ids) * D, D, bias=False)
        self.hidden_norm = nn.RMSNorm(D, eps=args.rms_norm_eps)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(D, eps=args.rms_norm_eps)
        self.rope = initialize_rope(
            args.head_dim,
            args.rope_theta,
            False,
            args.rope_scaling,
            args.max_position_embeddings,
        )
        if args.version == 2 and args.selector_rank > 0:
            self.candidate_selector = CandidateSelector(args)
        self._target = {}

    @property
    def block_size(self):
        return self.args.block_size

    @property
    def target_layer_ids(self):
        return self.args.target_layer_ids

    @property
    def context_window(self):
        """Context positions the draft can use, None if all of them."""
        if all(t == "sliding_attention" for t in self.args.layer_types):
            return self.args.sliding_window - 1
        return None

    def bind(self, target):
        """Use `target`'s token embedding and output head."""
        inner = target
        for name in ("language_model", "model"):
            if not hasattr(inner, "embed_tokens") and hasattr(inner, name):
                inner = getattr(inner, name)
        if not hasattr(inner, "embed_tokens") and hasattr(inner, "model"):
            inner = inner.model
        embed = inner.embed_tokens
        lm = getattr(target, "language_model", target)
        head = getattr(target, "lm_head", None) or getattr(lm, "lm_head", None)
        self._target = {
            "embed": embed,
            "head": head if head is not None else embed.as_linear,
            "scale": getattr(embed, "embed_scale", getattr(inner, "embed_scale", 1.0))
            * self.args.input_embedding_scale,
        }
        return self

    def make_cache(self):
        return [
            (
                RotatingKVCache(max_size=self.args.sliding_window - 1, keep=0)
                if t == "sliding_attention"
                else KVCache()
            )
            for t in self.args.layer_types
        ]

    def logits(self, h):
        out = self._target["head"](h) * self.args.output_multiplier
        cap = self.args.final_logit_softcapping
        if cap:
            out = mx.tanh(out / cap) * cap
        return out

    def propose(self, block, context, cache):
        """Tokens for `block`'s positions after the first (the last committed
        token; the others are mask tokens). `context`: the target's hidden
        states at the target layers for the positions committed since the
        last call, [B, S, n_layers * hidden]; it goes into `cache`."""
        h = self._target["embed"](block) * self._target["scale"]
        ctx = self.hidden_norm(self.fc(context))
        for layer, c in zip(self.layers, cache):
            h = layer(h, ctx, self.rope, c)
        h = self.norm(h[:, 1:])
        logits = self.logits(h)
        if "candidate_selector" in self:
            return self.candidate_selector(h, logits, block[:, 0])
        return mx.argmax(logits, axis=-1)

    def __call__(self, *args, **kwargs):
        raise TypeError("A DFlash drafter proposes blocks: use propose()")

    def sanitize(self, weights):
        out = {}
        for k, v in weights.items():
            if k.endswith(("predecessor_codebook", "successor_codebook")):
                k = k + ".weight"
            out[k] = v
        return out
