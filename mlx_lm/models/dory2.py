# Copyright © 2026 Apple Inc.
# NVIDIA Nemotron-Labs Dory 2.0 (looped hybrid gated delta product model), written
# from NVIDIA's vLLM branch (fladhak/vllm@dory2-rebase-20261103, PR 69214) and
# llama.cpp PR 32766.

import math
from dataclasses import dataclass
from typing import List, Optional

import mlx.core as mx
import mlx.nn as nn

from .base import (
    BaseModelArgs,
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from .cache import ArraysCache, KVCache
from .gated_delta import gated_delta_kernel, gated_delta_ops, normalize_qk


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "dory2"
    vocab_size: int = 131072
    hidden_size: int = 3072
    intermediate_size: int = 12288
    num_hidden_layers: int = 52
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-5
    linear_num_value_heads: int = 96
    linear_value_head_dim: int = 32
    linear_num_key_heads: int = 8
    linear_key_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    linear_num_householder: int = 3
    n_input_layers: int = 14
    n_recurrent_layers: int = 24
    n_output_layers: int = 14
    n_recurrent_loops: int = 4
    loop_conditioning_hidden_size: int = 256
    loop_conditioning_max_loops: int = 4
    loop_adapter_rank: int = 256
    loop_input_mixing: bool = True
    recurrent_kv_cache_mode: str = "per_loop"  # or "last_loop"
    layer_types: Optional[List[str]] = None
    tie_word_embeddings: bool = False
    max_position_embeddings: int = 262144

    def __post_init__(self):
        assert self.layer_types is not None, "dory2 needs layer_types"
        assert len(self.layer_types) == self.num_hidden_layers
        assert self.recurrent_kv_cache_mode in ("per_loop", "last_loop")
        n_io = self.n_input_layers + self.n_recurrent_layers + self.n_output_layers
        assert n_io == self.num_hidden_layers, (
            f"n_input_layers + n_recurrent_layers + n_output_layers ({n_io}) "
            f"must equal num_hidden_layers ({self.num_hidden_layers})"
        )


def _gated_delta(q, k, v, g, beta, state, mask, use_kernel):
    """The gated delta rule with precomputed decay ``g`` and write strength ``beta``."""
    if (
        use_kernel
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and k.shape[-1] % 32 == 0
    ):
        return gated_delta_kernel(q, k, v, g, beta, state, mask)
    return gated_delta_ops(q, k, v, g, beta, state, mask)


class GatedDeltaProduct(nn.Module):
    """Gated delta product: each token runs ``m`` gated delta rule steps (one per
    Householder key/value pair), the decay acts on its first step and the query reads
    the state after its last step. ``v``, ``k`` and ``b`` hold their ``m`` copies
    stacked; ``v, k, q`` pass one causal depthwise convolution."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.m = m = args.linear_num_householder
        self.hv, self.dv = args.linear_num_value_heads, args.linear_value_head_dim
        self.hk, self.dk = args.linear_num_key_heads, args.linear_key_head_dim
        self.value_dim = self.hv * self.dv
        self.key_dim = self.hk * self.dk
        self.conv_kernel_size = args.linear_conv_kernel_dim
        self.conv_dim = m * self.value_dim + (m + 1) * self.key_dim
        self.eps = args.rms_norm_eps
        H = args.hidden_size
        self.q_proj = nn.Linear(H, self.key_dim, bias=False)
        self.k_proj = nn.Linear(H, m * self.key_dim, bias=False)
        self.v_proj = nn.Linear(H, m * self.value_dim, bias=False)
        self.z_proj = nn.Linear(H, self.value_dim, bias=False)
        self.a_proj = nn.Linear(H, self.hv, bias=False)
        self.b_proj = nn.Linear(H, m * self.hv, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.A_log = mx.zeros((self.hv,))
        self.dt_bias = mx.ones((self.hv,))
        self.norm = nn.RMSNorm(self.value_dim, eps=self.eps)
        self.out_proj = nn.Linear(self.value_dim, H, bias=False)

    def __call__(self, x, mask=None, cache=None):
        B, T, _ = x.shape
        m = self.m
        mixed = mx.concatenate([self.v_proj(x), self.k_proj(x), self.q_proj(x)], -1)
        if mask is not None:
            mixed = mx.where(mask[..., None], mixed, 0)
        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (B, self.conv_kernel_size - 1, self.conv_dim), dtype=x.dtype
            )
        conv_input = mx.concatenate([conv_state, mixed], axis=1)
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            if cache.lengths is not None:
                ends = mx.clip(cache.lengths, 0, T)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        conv_out = nn.silu(self.conv1d(conv_input))

        vd, kd = m * self.value_dim, m * self.key_dim
        v = conv_out[..., :vd].reshape(B, T * m, self.hv, self.dv)
        k = conv_out[..., vd : vd + kd].reshape(B, T, m, self.hk, self.dk)
        q = conv_out[..., vd + kd :].reshape(B, T, 1, self.hk, self.dk)
        q, k = normalize_qk(q, k, inv_scale=self.dk**-0.5, eps=1e-6)
        # The query only matters on each token's last step (the others' outputs are
        # dropped), so it is simply repeated.
        q = mx.broadcast_to(q, k.shape).reshape(B, T * m, self.hk, self.dk)
        k = k.reshape(B, T * m, self.hk, self.dk)

        g = mx.exp(
            -mx.exp(self.A_log.astype(mx.float32))
            * nn.softplus(self.a_proj(x).astype(mx.float32) + self.dt_bias)
        )
        g = mx.concatenate(
            [g[:, :, None], mx.ones((B, T, m - 1, self.hv), dtype=g.dtype)], axis=2
        ).reshape(B, T * m, self.hv)
        beta = mx.sigmoid(self.b_proj(x)).reshape(B, T * m, self.hv)
        vmask = None
        if mask is not None:
            vmask = mx.repeat(mask, m, axis=1)

        state = cache[1] if cache is not None else None
        if state is None:
            state = mx.zeros((B, self.hv, self.dv, self.dk), dtype=mx.float32)
        out, state = _gated_delta(
            q, k, v, g, beta, state, vmask, use_kernel=not self.training
        )
        if cache is not None:
            cache[1] = state
            cache.advance(T)

        out = out.reshape(B, T, m, self.value_dim)[:, :, -1]
        # Gated RMSNorm, grouped by key head: norm(out * silu(z)) * weight.
        y = out * nn.silu(self.z_proj(x).astype(out.dtype))
        y = mx.fast.rms_norm(y.reshape(B, T, self.hk, -1), None, self.eps)
        y = y.reshape(B, T, self.value_dim) * self.norm.weight
        return self.out_proj(y.astype(x.dtype))


class Attention(nn.Module):
    """Grouped-query attention without positional embedding."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = d = args.head_dim
        H = args.hidden_size
        self.q_proj = nn.Linear(H, self.n_heads * d, bias=False)
        self.k_proj = nn.Linear(H, self.n_kv_heads * d, bias=False)
        self.v_proj = nn.Linear(H, self.n_kv_heads * d, bias=False)
        self.o_proj = nn.Linear(self.n_heads * d, H, bias=False)
        self.scale = 1.0 / math.sqrt(d)

    def __call__(self, x, mask=None, cache=None):
        B, T, _ = x.shape
        q = self.q_proj(x).reshape(B, T, self.n_heads, -1).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, T, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, T, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        o = scaled_dot_product_attention(
            q, k, v, cache=cache, scale=self.scale, mask=mask
        )
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(B, T, -1))


class MLP(nn.Module):
    """Squared-ReLU MLP."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.relu2(self.up_proj(x)))


class LoopConditioning(nn.Module):
    """Heads and low-rank adapter of one conditioned sublayer (recurrent and output
    blocks): FiLM scale and shift of the normed input, adapter gate, branch gate."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        H, c, r = (
            args.hidden_size,
            args.loop_conditioning_hidden_size,
            args.loop_adapter_rank,
        )
        self.gamma_head = nn.Linear(c, H)
        self.beta_head = nn.Linear(c, H)
        self.gate_head = nn.Linear(c, H)
        if r:
            self.up_proj = nn.Linear(r, H, bias=False)
            self.down_proj = nn.Linear(H, r, bias=False)
            self.adapter_gate = nn.Linear(c, r)

    def vectors(self, c):
        ag = self.adapter_gate(c) if "adapter_gate" in self else None
        return (1 + self.gamma_head(c), self.beta_head(c), ag, 1 + self.gate_head(c))

    def modulate(self, normed, vec):
        scale, shift, ag, _ = vec
        y = scale * normed + shift
        if ag is not None:
            y = y + self.up_proj(ag * self.down_proj(y))
        return y


class DecoderLayer(nn.Module):
    """One pre-norm residual sublayer: gated delta product, attention or MLP."""

    def __init__(self, args: ModelArgs, idx: int):
        super().__init__()
        self.layer_type = args.layer_types[idx]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        if self.layer_type == "linear_attention":
            self.mixer = GatedDeltaProduct(args)
        elif self.layer_type == "full_attention":
            self.mixer = Attention(args)
        else:
            self.mixer = MLP(args)
        if idx >= args.n_input_layers:
            self.loop_conditioning = LoopConditioning(args)

    @property
    def has_cache(self):
        return self.layer_type != "mlp"

    def __call__(self, x, mask=None, cache=None, cond=None):
        h = self.norm(x)
        if cond is not None:
            h = self.loop_conditioning.modulate(h, cond)
        if self.layer_type == "mlp":
            h = self.mixer(h)
        else:
            h = self.mixer(h, mask, cache)
        if cond is not None:
            h = h * cond[3]
        return x + h


class LoopConditioner(nn.Module):
    """``(progress, budget) -> c``: sinusoidal embeddings, Linear, SiLU, Linear."""

    def __init__(self, cond_dim: int):
        super().__init__()
        self.cond_dim = cond_dim
        self.mlp = [
            nn.Linear(2 * cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        ]

    def _embed(self, value):
        half = self.cond_dim // 2
        freqs = mx.exp(-math.log(100.0) * mx.arange(half, dtype=mx.float32) / half)
        args = value * freqs * 100.0
        return mx.concatenate([mx.cos(args), mx.sin(args)])

    def __call__(self, progress: float, budget: float):
        x = mx.concatenate([self._embed(progress), self._embed(budget)])
        x = x.astype(self.mlp[0].bias.dtype)
        for layer in self.mlp:
            x = layer(x)
        return x


class LoopSeam(nn.Module):
    """Loop entry (re-entries: conditioned RMSNorm of the loop input plus a mix of the
    input block's output) and exit (gated blend from the pre-loop state)."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        H, c = args.hidden_size, args.loop_conditioning_hidden_size
        self.entry_norm = nn.RMSNorm(H, eps=args.rms_norm_eps)
        self.entry_gamma = nn.Linear(c, H)
        self.entry_beta = nn.Linear(c, H)
        self.exit_gate = nn.Linear(c, H)
        if args.loop_input_mixing:
            self.input_mix = nn.Linear(c, H)


class StateUpdate(nn.Module):
    """``state + sigmoid(W x + b) * softplus(base_alpha_raw) * (new - state)``, with
    ``x`` the loop input."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.proj = nn.Linear(args.hidden_size, args.hidden_size)
        self.base_alpha_raw = mx.zeros((args.hidden_size,))

    def __call__(self, state, new_state, loop_input):
        beta = mx.sigmoid(self.proj(loop_input)) * nn.softplus(self.base_alpha_raw)
        return state + beta * (new_state - state)


class Dory2Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm_f = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.loop_conditioner = LoopConditioner(args.loop_conditioning_hidden_size)
        self.loop_seam = LoopSeam(args)
        self.state_update = StateUpdate(args)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Dory2Model(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self._plan = None

    @property
    def layers(self):
        return self.model.layers

    def set_recurrent_loops(self, n: int):
        # Caches made before this have the old loop count's layout.
        self.args.n_recurrent_loops = n
        self._plan = None

    def _cache_plan(self):
        """Cache index of each (layer, loop). Gated delta product states are per loop
        in both modes; attention keys and values of the recurrent block are per loop,
        or one cache rewritten by every loop with ``last_loop``."""
        if self._plan is None:
            a = self.args
            lo, hi = a.n_input_layers, a.n_input_layers + a.n_recurrent_layers
            plan, n = {}, 0
            for i, t in enumerate(a.layer_types):
                if t == "mlp":
                    continue
                if lo <= i < hi:
                    shared = (
                        t == "full_attention"
                        and a.recurrent_kv_cache_mode == "last_loop"
                    )
                    for l in range(a.n_recurrent_loops):
                        if l == 0 or not shared:
                            idx, n = n, n + 1
                        plan[(i, l)] = idx
                else:
                    plan[(i, 0)] = n
                    n += 1
            self._plan = (plan, n)
        return self._plan

    def make_cache(self):
        plan, n = self._cache_plan()
        caches = [None] * n
        for (i, _), idx in plan.items():
            if caches[idx] is None:
                linear = self.args.layer_types[i] == "linear_attention"
                caches[idx] = ArraysCache(size=2) if linear else KVCache()
        return caches

    def _conditions(self, n):
        """Conditioning vectors of loop ``t`` (``t == n``: the output block) of an
        ``n``-loop forward, per conditioned layer, plus the loop seam's."""
        a = self.args
        kmax = a.loop_conditioning_max_loops
        budget = min(n, kmax) / kmax
        m = self.model
        seam = m.loop_seam
        conds, seams = [], []
        for t in range(n + 1):
            c = m.loop_conditioner((t + 1) / n if t < n else 1.0, budget)
            conds.append(
                {
                    i: m.layers[i].loop_conditioning.vectors(c)
                    for i in range(a.n_input_layers, a.num_hidden_layers)
                }
            )
            seams.append(
                (
                    1 + seam.entry_gamma(c),
                    seam.entry_beta(c),
                    seam.input_mix(c) if "input_mix" in seam else None,
                    (1.0 if t == 0 else 0.0) + seam.exit_gate(c),
                )
            )
        return conds, seams

    def __call__(self, inputs, cache=None, input_embeddings=None):
        a = self.args
        m = self.model
        plan, n_caches = self._cache_plan()
        if cache is None:
            cache = [None] * n_caches
        h = m.embed_tokens(inputs) if input_embeddings is None else input_embeddings
        T = h.shape[1]

        first_attn = next(
            i for i, t in enumerate(a.layer_types) if t == "full_attention"
        )
        first_ssm = next(
            i for i, t in enumerate(a.layer_types) if t == "linear_attention"
        )
        fa_mask = create_attention_mask(h, cache[plan[(first_attn, 0)]])
        ssm_mask = create_ssm_mask(h, cache[plan[(first_ssm, 0)]])

        def run(i, x, loop, cond=None):
            layer = m.layers[i]
            if not layer.has_cache:
                return layer(x, cond=cond)
            mask = ssm_mask if layer.layer_type == "linear_attention" else fa_mask
            return layer(x, mask, cache[plan[(i, loop)]], cond)

        n = a.n_recurrent_loops
        lo, hi = a.n_input_layers, a.n_input_layers + a.n_recurrent_layers
        conds, seams = self._conditions(n)
        for i in range(lo):
            h = run(i, h, 0)
        input_h = h
        state = input_h
        shared_kv = a.recurrent_kv_cache_mode == "last_loop"
        for l in range(n):
            entry_scale, entry_shift, input_mix, exit_gate = seams[l]
            loop_input = state + input_h
            x = loop_input
            if l > 0:
                x = entry_scale * m.loop_seam.entry_norm(loop_input) + entry_shift
                if input_mix is not None:
                    x = x + input_mix * input_h
            for i in range(lo, hi):
                x = run(i, x, l, conds[l][i])
            if shared_kv and l < n - 1:
                # last_loop: undo this loop's writes so the next loop overwrites them.
                for i in range(lo, hi):
                    if a.layer_types[i] == "full_attention":
                        c = cache[plan[(i, l)]]
                        if c is not None:
                            c.trim(T)
            new_state = m.state_update(state, x, loop_input)
            state = state + exit_gate * (new_state - state)
        h = state
        for i in range(hi, a.num_hidden_layers):
            h = run(i, h, 0, conds[n][i])
        h = m.norm_f(h)
        if a.tie_word_embeddings:
            return m.embed_tokens.as_linear(h)
        return self.lm_head(h)

    def sanitize(self, weights):
        out = {}
        for k, v in weights.items():
            if k.endswith(".conv1d.weight") and v.ndim == 3 and v.shape[1] == 1:
                v = v.moveaxis(2, 1)
            out[k] = v
        return out

    @property
    def quant_predicate(self):
        # The loop conditioning (small: heads, adapters, seam, state update) and the
        # gated delta product's decay and write-strength projections stay unquantized.
        def predicate(path, _):
            keep = (
                "loop_conditioning",
                "loop_conditioner",
                "loop_seam",
                "state_update",
                "mixer.a_proj",
                "mixer.b_proj",
            )
            return not any(s in path for s in keep)

        return predicate

    @property
    def cast_predicate(self):
        return lambda k: "A_log" not in k
