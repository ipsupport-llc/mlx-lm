# Copyright © 2026 Apple Inc.

# Muse Glimmer (Meta, 2026-08-10) — text-tower support for mlx-lm.
#
# Glimmer is multimodal; this implements the language model only, which is what
# text/agentic inference needs. Architecture verified against Meta's reference
# transformers implementation (transformers 5.15 modeling_muse_glimmer.py).
#
# Glimmer-specific details (vs a standard Gemma/Llama block):
#   * gated attention output: attn * sigmoid(gate_proj(x)) before o_proj
#   * scaleless RMSNorm on Q and K, then Q scaled by qk_scale_factor
#   * [local, local, local, global] layer pattern; RoPE on local layers only,
#     global layers run NoPE (no positional embedding)
#   * scaleless RMSNorm applied to the token embeddings
#   * "centered" RMSNorm (output = norm(x) * (1 + weight)) on the four
#     per-block norms; standard RMSNorm on the final norm
from dataclasses import dataclass
from typing import List, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .base import BaseModelArgs, create_attention_mask, scaled_dot_product_attention
from .cache import KVCache, RotatingKVCache
from .muse_glimmer_vision import VisionAdapter, VisionConfig, VisionModel

# Glimmer answers in Muse Spark's message format (to=self / to=user
# headers, <|eom|> between messages): its state machine transitions.
# Stop on <|eot|>, not on <|eom|>.
TOKENIZER_DEFAULTS = {
    "chat_template_type": "muse_spark",
    "eos_token_ids": [200001, 200008],
}


# Sliding-window cache slots kept beyond the window (DFlash 2 blocks are 16).
ROLLBACK_SLACK = 16


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "muse_glimmer"
    hidden_size: int = 6656
    num_hidden_layers: int = 52
    intermediate_size: int = 19968
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    vocab_size: int = 202048
    rms_norm_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    sliding_window: int = 2048
    qk_scale_factor: float = 3.87
    hidden_activation: str = "silu"
    max_position_embeddings: int = 131072
    rope_theta: float = 500000.0
    rope_parameters: Optional[dict] = None
    layer_types: Optional[List[str]] = None
    layer_rope_theta: Optional[List[float]] = None
    tie_word_embeddings: bool = False
    final_logit_softcapping: float = 20.0
    output_multiplier: float = 0.19611613513818404
    vision_config: Optional[dict] = None
    image_token_id: Optional[int] = None
    video_token_id: Optional[int] = None
    out_hidden_size: Optional[int] = None
    projector_hidden_size: int = 4096
    projector_hidden_act: str = "gelu"

    @classmethod
    def from_dict(cls, params):
        # Some component-quantized checkpoints write config["quantization"]'s
        # per-module overrides keyed by the checkpoint's own raw tensor-name
        # convention (language_model.model.*, language_model.lm_head) rather
        # than this model's actual internal module-tree path (model.*,
        # lm_head) -- Model.sanitize() strips the "language_model." prefix
        # on load, but load_model()'s quantize step reads config["quantization"]
        # directly by internal path, so a raw-keyed override silently misses
        # and falls back to the global default bit-width instead of the
        # checkpoint's intended one. params IS the same dict object
        # load_model() later reads config["quantization"] from, so
        # normalizing these keys here (in place) fixes it for every caller,
        # not just this classmethod.
        quant = params.get("quantization")
        if isinstance(quant, dict):
            for key in list(quant):
                value = quant[key]
                if not isinstance(value, dict):
                    continue
                if key.startswith("language_model.model."):
                    new_key = "model." + key[len("language_model.model.") :]
                elif key == "language_model.lm_head" or key.startswith(
                    "language_model.lm_head."
                ):
                    new_key = "lm_head" + key[len("language_model.lm_head") :]
                elif key.startswith("model.language_model."):
                    new_key = "model." + key[len("model.language_model.") :]
                else:
                    continue
                quant[new_key] = quant.pop(key)
        # Meta's original checkpoint nests the language-model fields under
        # "text_config"; the mlx-community conversions flatten them. Accept both.
        if "text_config" in params:
            merged = dict(params)
            merged.update(params["text_config"])
            params = merged
        fields = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in params.items() if k in fields})

    def __post_init__(self):
        # rope_theta may live under rope_parameters (as in Meta's config)
        if self.rope_parameters and "rope_theta" in self.rope_parameters:
            self.rope_theta = self.rope_parameters["rope_theta"]
        if self.layer_types is None:
            # default [local, local, local, global] repeating
            pat = ["sliding_attention"] * 3 + ["full_attention"]
            self.layer_types = (pat * (self.num_hidden_layers // 4 + 1))[
                : self.num_hidden_layers
            ]
        if self.layer_rope_theta is None:
            self.layer_rope_theta = [
                0 if t == "full_attention" else self.rope_theta
                for t in self.layer_types
            ]


class CenteredRMSNorm(nn.Module):
    """RMSNorm with a zero-centered scale: out = norm(x) * (1 + weight)."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = mx.zeros((dim,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, 1.0 + self.weight, self.eps)


class Attention(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        dim = args.hidden_size
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        self.qk_scale_factor = args.qk_scale_factor

        self.layer_type = args.layer_types[layer_idx]
        self.is_sliding = self.layer_type == "sliding_attention"
        self.use_rope = bool(args.layer_rope_theta[layer_idx])

        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
        self.gate_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)

        self.eps = args.rms_norm_eps
        if self.use_rope:
            self.rope = nn.RoPE(self.head_dim, traditional=False, base=args.rope_theta)

    def __call__(self, x: mx.array, mask=None, cache=None) -> mx.array:
        B, L, _ = x.shape

        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim)
        k = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)

        # Scaleless QK-norm over head_dim; Q additionally scaled.
        q = mx.fast.rms_norm(q, None, self.eps) * self.qk_scale_factor
        k = mx.fast.rms_norm(k, None, self.eps)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        if self.use_rope:
            offset = cache.offset if cache is not None else 0
            q = self.rope(q, offset=offset)
            k = self.rope(k, offset=offset)

        if cache is not None:
            k, v = cache.update_and_fetch(k, v)

        out = scaled_dot_product_attention(
            q, k, v, cache=cache, scale=self.scale, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)

        # Glimmer's output gate.
        out = out * mx.sigmoid(self.gate_proj(x))
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.gate_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(args, layer_idx)
        self.mlp = MLP(args)
        self.input_layernorm = CenteredRMSNorm(args.hidden_size, args.rms_norm_eps)
        self.post_attention_layernorm = CenteredRMSNorm(
            args.hidden_size, args.post_norm_eps
        )
        self.pre_feedforward_layernorm = CenteredRMSNorm(
            args.hidden_size, args.rms_norm_eps
        )
        self.post_feedforward_layernorm = CenteredRMSNorm(
            args.hidden_size, args.post_norm_eps
        )

    def __call__(self, x: mx.array, mask=None, cache=None) -> mx.array:
        residual = x
        h = self.input_layernorm(x)
        h = self.self_attn(h, mask, cache)
        h = self.post_attention_layernorm(h)
        h = residual + h

        residual = h
        h = self.pre_feedforward_layernorm(h)
        h = self.mlp(h)
        h = self.post_feedforward_layernorm(h)
        return residual + h


class MuseGlimmerModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.embed_eps = args.rms_norm_eps
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.window = args.sliding_window

    def _masks(self, h, cache):
        made, out = {}, []
        for layer, c in zip(self.layers, cache):
            t = layer.self_attn.layer_type
            if t not in made:
                if t == "sliding_attention":
                    made[t] = create_attention_mask(h, c, window_size=self.window)
                else:
                    made[t] = create_attention_mask(h, c)
            out.append(made[t])
        return out

    def embed(self, inputs: mx.array) -> mx.array:
        # Scaleless RMSNorm on the embeddings (not Gemma's sqrt scaling).
        return mx.fast.rms_norm(self.embed_tokens(inputs), None, self.embed_eps)

    def __call__(self, inputs: mx.array, cache=None, input_embeddings=None):
        h = self.embed(inputs) if input_embeddings is None else input_embeddings

        if cache is None:
            cache = [None] * len(self.layers)

        masks = self._masks(h, cache)
        for layer, c, mask in zip(self.layers, cache, masks):
            h = layer(h, mask, c)
        return self.norm(h)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = MuseGlimmerModel(args)
        self.tie_word_embeddings = args.tie_word_embeddings
        if not self.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self.vision_tower = None
        if args.vision_config is not None and args.image_token_id is not None:
            self.vision_tower = VisionModel(VisionConfig.from_dict(args.vision_config))
            merged_hidden_size = (
                args.vision_config.get("hidden_size", 1536)
                * self.vision_tower.merge_size**2
            )
            self.vision_adapter = VisionAdapter(
                args.out_hidden_size or merged_hidden_size,
                args.projector_hidden_size,
                args.projector_hidden_act,
            )
            self.vision_projection = nn.Linear(
                args.projector_hidden_size, args.hidden_size, bias=False
            )

    def __call__(
        self,
        inputs: mx.array,
        cache=None,
        input_embeddings: Optional[mx.array] = None,
    ):
        # input_embeddings: already normalized (embed_with_images).
        out = self.model(inputs, cache=cache, input_embeddings=input_embeddings)
        if self.tie_word_embeddings:
            out = self.model.embed_tokens.as_linear(out)
        else:
            out = self.lm_head(out)
        out = out * self.args.output_multiplier
        cap = self.args.final_logit_softcapping
        return mx.tanh(out / cap) * cap

    def image_features(
        self, pixel_values: mx.array, grid_thw: np.ndarray, pool_factor: int = 1
    ) -> mx.array:
        """Image tokens [N, hidden_size], one row per merged patch, in the
        order `grid_thw` lists the images (videos: pool_factor, see
        video_features)."""
        features = self.vision_tower(pixel_values, grid_thw, pool_factor)
        features = self.vision_adapter(features)
        features = self.vision_projection(features)
        # The perception embedding norm: the same scaleless RMSNorm as the
        # text embeddings, so image rows enter the decoder on that scale.
        return mx.fast.rms_norm(features, None, self.model.embed_eps)

    def video_features(self, pixel_values: mx.array, grid_thw: np.ndarray) -> mx.array:
        """Video tokens [N, hidden_size]: each frame pair (grid_thw's t) is
        encoded on its own, then pooled by the config's
        video_compression_ratio (Glimmer 1.5: 2 x 2) before the merge."""
        return self.image_features(
            pixel_values, grid_thw, self.vision_tower.video_pool_factor
        )

    def _place(self, embeds, input_ids, token_id, features, what):
        mask = (input_ids == token_id)[0]
        positions = mx.array(
            [i for i, m in enumerate(mask.tolist()) if m], dtype=mx.int32
        )
        if positions.shape[0] != features.shape[0]:
            raise ValueError(
                f"{positions.shape[0]} {what} tokens for {features.shape[0]} {what} features"
            )
        if positions.shape[0]:
            embeds[0, positions] = features.astype(embeds.dtype)

    def embed_with_images(
        self,
        input_ids: mx.array,
        pixel_values: Optional[mx.array],
        grid_thw: Optional[np.ndarray],
        video_pixel_values: Optional[mx.array] = None,
        video_grid_thw: Optional[np.ndarray] = None,
    ) -> mx.array:
        """Token embeddings [1, L, H] with the image placeholder rows
        replaced by the image features and the video placeholder rows by
        the video features, in order."""
        embeds = self.model.embed(input_ids)
        if pixel_values is not None:
            self._place(
                embeds,
                input_ids,
                self.args.image_token_id,
                self.image_features(pixel_values, grid_thw),
                "image",
            )
        if video_pixel_values is not None:
            if self.args.video_token_id is None:
                raise ValueError("This checkpoint has no video_token_id.")
            self._place(
                embeds,
                input_ids,
                self.args.video_token_id,
                self.video_features(video_pixel_values, video_grid_thw),
                "video",
            )
        return embeds

    def sanitize(self, weights):
        vision = ("vision_tower", "vision_adapter", "vision_projection")
        # A text-only checkpoint whose config keeps vision_config.
        if not any(
            k.removeprefix("model.").startswith(vision) and "position_ids" not in k
            for k in weights
        ):
            self.vision_tower = self.vision_adapter = self.vision_projection = None
        out = {}
        for k, v in weights.items():
            # Some checkpoints nest vision/text weights directly
            # (vision_tower.*), others under a top-level model. prefix
            # (model.vision_tower.*) -- check with that prefix stripped.
            bare = k[len("model.") :] if k.startswith("model.") else k
            if bare.startswith(vision):
                if self.vision_tower is None:
                    continue
                k = bare.replace("vision_tower.vision_model.", "vision_tower.", 1)
                if "position_ids" in k:
                    continue
                out[k] = v
                continue
            # Meta/MLX nest the text tower under language_model.*
            if k.startswith("language_model.model."):
                k = "model." + k[len("language_model.model.") :]
            elif k.startswith("language_model.lm_head."):
                k = "lm_head." + k[len("language_model.lm_head.") :]
            elif k.startswith("model.language_model."):
                k = "model." + k[len("model.language_model.") :]
            out[k] = v
        return out

    @property
    def layers(self):
        return self.model.layers

    @property
    def head_dim(self):
        return self.args.head_dim

    @property
    def n_kv_heads(self):
        return self.args.num_key_value_heads

    def restore_cache_slack(self, cache):
        """Set the rollback slack on sliding-window caches this model made
        (a cache rebuilt from its state or a batch has none)."""
        size = self.args.sliding_window + ROLLBACK_SLACK
        for c in cache:
            if isinstance(c, RotatingKVCache) and c.max_size == size and c.keep == 0:
                c.slack = ROLLBACK_SLACK

    def make_cache(self):
        caches = []
        for lt in self.args.layer_types:
            if lt == "sliding_attention":
                # 16 slots past the window (masked out, see _masks): a
                # speculative block can be rolled back after the window fills.
                caches.append(
                    RotatingKVCache(
                        max_size=self.args.sliding_window + ROLLBACK_SLACK,
                        keep=0,
                        slack=ROLLBACK_SLACK,
                    )
                )
            else:
                caches.append(KVCache())
        return caches
