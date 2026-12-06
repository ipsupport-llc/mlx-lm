# Copyright © 2026 Apple Inc.

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.common import splice
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.qwen4_exp import checkpoint
from mlx_lm.models.qwen4_exp.config import ModelArgs, TextArgs, VisionArgs
from mlx_lm.models.qwen4_exp.layers import (
    DecoderLayer,
    GatedResidual,
    RMSNorm,
    image_positions,
)
from mlx_lm.models.qwen4_exp.vision import VisionModel

__all__ = [
    "Model",
    "Qwen4ExpModel",
]


def _image_deltas(
    ids: np.ndarray, grids: list[tuple[int, int]], token_id: int
) -> np.ndarray:
    """The position minus the index of each token, as get_rope_index in HF."""
    deltas = np.zeros((ids.size, 3), dtype=np.int32)
    is_image = ids == token_id
    starts = np.flatnonzero(is_image & ~np.concatenate([[False], is_image[:-1]]))
    if len(starts) != len(grids):
        raise ValueError(f"The prompt has {len(starts)} images, not {len(grids)}.")
    shift = end = 0
    for start, (gh, gw) in zip(starts, grids):
        deltas[end:start] = shift
        rows, cols = np.divmod(np.arange(gh * gw), gw)
        pos = start + shift
        end = start + gh * gw
        deltas[start:end] = (
            pos
            + np.stack([0 * rows, rows, cols], axis=-1)
            - np.arange(start, end)[:, None]
        )
        shift = pos + max(gh, gw) - end
    deltas[end:] = shift
    return deltas


@dataclass
class _ImagePrompt:
    """The deltas from `embed_inputs`, taken by the next prefill calls."""

    deltas: mx.array
    start: int = 0
    carry: Any = 0
    # The deltas cover the whole prompt, of which the server feeds the part
    # past its prompt cache: they're taken from the cache's offset on.
    whole_prompt: bool = False


class Qwen4ExpModel(nn.Module):
    def __init__(self, args: TextArgs, vision: VisionArgs | None = None):
        super().__init__()
        self.hc = args.hc_count
        self.block = args.indexer_compress_ratio
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            DecoderLayer(args, layer_idx=i) for i in range(args.num_hidden_layers)
        ]
        # No final norm: the mixer normalizes the streams before it merges them.
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)
        self.first_attention = args.layer_types.index("full_attention")
        self.first_linear = args.layer_types.index("linear_attention")
        if vision is not None:
            self.vision_tower = VisionModel(vision)

    def __call__(
        self,
        ids: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
        deltas: mx.array | None = None,
        *,
        sink: list | None = None,
        mix: bool = True,
    ) -> mx.array:
        """`mix=False` returns the hyper-connection streams before the final
        mixer, [B, S, hc * hidden], which the MTP head reads."""
        h = self.embed_tokens(ids) if input_embeddings is None else input_embeddings
        if cache is None:
            cache = [None] * len(self.layers)

        # Each kind of layer shares the mask of its first layer.
        attn_cache = cache[self.first_attention]
        mask = create_attention_mask(
            h, cache=attn_cache[0] if attn_cache is not None else None
        )
        # The deltanet and PLE must skip the padding.
        conv_mask = create_ssm_mask(h, cache=cache[self.first_linear])
        positions = image_positions(
            deltas,
            self.position_state(cache),
            attn_cache[0].offset if attn_cache is not None else 0,
            length=h.shape[1],
            block=self.block,
            sink=sink,
        )

        h = mx.tile(h, (1, 1, self.hc))
        for layer, c in zip(self.layers, cache, strict=True):
            h = layer(
                h,
                mask=mask,
                conv_mask=conv_mask,
                cache=c,
                ids=ids,
                positions=positions,
                sink=sink,
            )
        return self.hyper_connection_mixer(h) if mix else h

    def position_state(self, cache: list[Any] | None) -> ArraysCache | None:
        if cache is None or cache[self.first_attention] is None:
            return None
        if "vision_tower" not in self:
            return None
        caches = cache[self.first_attention].caches
        # A prompt cache saved without the position state (before image input).
        return caches[2] if len(caches) > 2 else None


class MTP(nn.Module):
    """The multi-token-prediction head: from the backbone's hyper-connection
    streams at position t and the token at t+1, the logits for t+2. The
    streams are normalized together (one RMS over hc * hidden), each joined
    with the token's embedding, run through one full-attention layer, and
    merged by the head's own mixer."""

    def __init__(self, args: TextArgs):
        super().__init__()
        self.hc = args.hc_count
        d = args.hidden_size
        eps = args.rms_norm_eps
        self.pre_fc_norm_hidden = RMSNorm(self.hc * d, eps=eps)
        self.pre_fc_norm_embedding = RMSNorm(d, eps=eps)
        self.fc_embedding = nn.Linear(d, d, bias=False)
        self.fc_hidden = nn.Linear(d, d, bias=False)
        self.layers = [
            DecoderLayer(args, layer_idx=i, mtp=True)
            for i in range(args.mtp_num_hidden_layers)
        ]
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)

    def __call__(
        self, hidden: mx.array, embeddings: mx.array, cache: list[Any]
    ) -> mx.array:
        B, S, _ = hidden.shape
        h = self.pre_fc_norm_hidden(hidden).reshape(B, S, self.hc, -1)
        e = self.pre_fc_norm_embedding(embeddings)
        # fc([e ; h_s]) for every stream s, as two matmuls.
        x = (self.fc_hidden(h) + self.fc_embedding(e)[..., None, :]).reshape(B, S, -1)
        mask = create_attention_mask(x, cache=cache[0][0])
        for layer, c in zip(self.layers, cache, strict=True):
            x = layer(x, mask=mask, conv_mask=None, cache=c, ids=None)
        return x


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Qwen4ExpModel(args.text, args.vision)
        if not args.text.tie_word_embeddings:
            self.lm_head = nn.Linear(
                args.text.hidden_size, args.text.vocab_size, bias=False
            )
        # Dropped by `sanitize` when the weights have no head.
        self.mtp = MTP(args.text) if args.text.mtp_num_hidden_layers > 0 else None
        self._image_prompt = None

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        deltas = None
        if input_embeddings is not None and self._image_prompt is not None:
            deltas = self._take_deltas(input_embeddings.shape[1], cache)
        return self._lm_head(self.model(inputs, cache, input_embeddings, deltas))

    def _lm_head(self, x: mx.array) -> mx.array:
        if self.args.text.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(x)
        return self.lm_head(x)

    # Self-speculative decoding with the MTP head (generate.mtp_generate_step).

    def backbone(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        ssm_sink: list | None = None,
    ) -> mx.array:
        """The hyper-connection streams before the final mixer, which the MTP
        head reads. `ssm_sink` collects what `rollback_speculative_cache`
        needs to roll the recurrent states back."""
        return self.model(inputs, cache, sink=ssm_sink, mix=False)

    def logits_from_backbone(self, hidden: mx.array) -> mx.array:
        return self._lm_head(self.model.hyper_connection_mixer(hidden))

    def make_mtp_cache(self) -> list[Any]:
        # The attention keys and values, then the indexer keys.
        return [CacheList(KVCache(), KVCache()) for _ in self.mtp.layers]

    def mtp_step(
        self, hidden: mx.array, tokens: mx.array, mtp_cache: list[Any]
    ) -> tuple[mx.array, mx.array]:
        """One MTP forward over S positions. hidden: [B, S, hc * hidden], the
        backbone's (or a previous mtp_step's) streams at positions p..p+S-1;
        tokens: [B, S], the tokens at p+1..p+S. Returns the logits for
        p+2..p+S+1 and the streams to chain another step from. The head's
        cache counts its own positions (text RoPE): image prompts would need
        the mRoPE deltas here (mtp_generate_step takes no input_embeddings)."""
        h = self.mtp(hidden, self.model.embed_tokens(tokens), mtp_cache)
        return self._lm_head(self.mtp.hyper_connection_mixer(h)), h

    def rollback_speculative_cache(
        self, caches: list[Any], sink: list, keep: int, block_size: int
    ) -> None:
        """Rewind the caches after a backbone forward over `block_size` tokens
        of which the first `keep` are kept: the attention and indexer caches
        trim, the recurrent states (deltanet, PLE, image positions) roll back
        with what that forward put in `sink`. One sequence."""
        trim = block_size - keep
        if trim == 0:
            return
        for c in caches:
            for inner in getattr(c, "caches", (c,)):
                if inner.is_trimmable():
                    inner.trim(trim)
                elif (
                    getattr(inner, "lengths", None) is not None
                    or getattr(inner, "left_padding", None) is not None
                ):
                    raise ValueError(
                        "rollback_speculative_cache supports single-sequence caches only"
                    )
        for restore in sink:
            restore(keep)

    def _take_deltas(self, n: int, cache: list[Any] | None) -> mx.array:
        prompt = self._image_prompt
        if prompt.start == 0 and prompt.whole_prompt:
            kv = cache[self.model.first_attention][0] if cache is not None else None
            prompt.start = kv.offset if kv is not None else 0
        elif prompt.start == 0:
            # Continue from the positions in the cache.
            state = self.model.position_state(cache)
            if state is not None and state[0] is not None:
                prompt.carry = state[0][:, -1].max(axis=-1)[:, None, None]
        deltas = prompt.deltas[None, prompt.start : prompt.start + n] + prompt.carry
        prompt.start += n
        if prompt.start >= prompt.deltas.shape[0]:
            self._image_prompt = None
        return deltas

    def clear_image_prompt(self) -> None:
        """Drops the image positions of an image request that didn't finish."""
        self._image_prompt = None

    def embed_inputs(
        self,
        inputs: mx.array,
        *,
        pixel_values: mx.array | list[mx.array] | None = None,
        whole_prompt: bool = False,
    ) -> mx.array:
        """Embeds the image rows; the next prefill calls take their positions.
        With `whole_prompt` the inputs are the whole prompt and prefill starts
        where the prompt cache ends (mlx_lm.server)."""
        self._image_prompt = None
        h = self.model.embed_tokens(inputs)
        if pixel_values is None:
            return h
        if isinstance(pixel_values, mx.array) and pixel_values.ndim == 3:
            pixel_values = [pixel_values]
        tower = self.model.vision_tower
        rows = mx.concatenate([tower(p) for p in pixel_values])
        h = splice(h, inputs, rows=rows, token_id=self.args.image_token_id)
        unit = tower.patch_size * tower.merge
        grids = [(p.shape[1] // unit, p.shape[2] // unit) for p in pixel_values]
        ids = np.array(inputs).reshape(-1)
        deltas = _image_deltas(ids, grids, self.args.image_token_id)
        self._image_prompt = _ImagePrompt(mx.array(deltas), whole_prompt=whole_prompt)
        return h

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return checkpoint.sanitize(self, weights)

    @property
    def quant_predicate(self) -> Callable[[str, nn.Module], bool]:
        def predicate(path: str, _: nn.Module) -> bool:
            # The MoE router and the vision tower are not quantized.
            return not path.endswith("mlp.gate") and "vision_tower" not in path

        return predicate

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.model.layers

    def make_cache(self) -> list[Any]:
        caches = []
        for i, layer in enumerate(self.layers):
            if layer.layer_type == "full_attention":
                c = [KVCache(), KVCache()]
                if i == self.model.first_attention and "vision_tower" in self.model:
                    c.append(ArraysCache(1))
                caches.append(CacheList(*c))
            else:
                # The deltanet conv and recurrent state; a PLE layer adds its
                # conv state and n-gram context.
                caches.append(ArraysCache(2 if layer.ple is None else 4))
        return caches
