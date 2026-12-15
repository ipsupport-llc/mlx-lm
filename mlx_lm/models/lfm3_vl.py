# Copyright © 2026 Apple Inc.

from dataclasses import dataclass
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from . import lfm3
from .base import BaseModelArgs
from .lfm3_vl_vision import Projector, VisionConfig, VisionModel


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    text_config: dict
    vision_config: Optional[dict] = None
    image_token_id: Optional[int] = None
    downsample_factor: int = 2
    projector_hidden_size: int = 4096
    projector_hidden_act: str = "gelu"
    projector_bias: bool = True
    projector_layer_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True

    def __post_init__(self):
        self.text_config.setdefault("tie_word_embeddings", self.tie_word_embeddings)
        if self.projector_hidden_act != "gelu":
            raise ValueError(
                f"LFM3-VL projector activation {self.projector_hidden_act} is not supported"
            )


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.language_model = lfm3.Model(lfm3.ModelArgs.from_dict(args.text_config))
        self.vision_tower = None
        if args.vision_config is not None and args.image_token_id is not None:
            vision = VisionConfig.from_dict(args.vision_config)
            self.vision_tower = VisionModel(vision)
            self.multi_modal_projector = Projector(
                vision.hidden_size,
                self.language_model.args.hidden_size,
                args.projector_hidden_size,
                args.downsample_factor,
                args.projector_bias,
                args.projector_layer_norm_eps,
            )

    def __call__(
        self,
        inputs: mx.array,
        cache=None,
        input_embeddings: Optional[mx.array] = None,
    ):
        return self.language_model(
            inputs, cache=cache, input_embeddings=input_embeddings
        )

    def image_features(self, pixel_values: mx.array, grid_thw) -> mx.array:
        """Image tokens [N, D] for the patches of all images, in order.
        grid_thw: (frames, rows, cols) of each image's patch grid."""
        dtype = self.vision_tower.patchifier.weight.dtype
        if dtype not in (mx.float16, mx.bfloat16, mx.float32):
            dtype = self.multi_modal_projector.layer_norm.weight.dtype
        out, start = [], 0
        for t, h, w in (tuple(int(v) for v in g) for g in grid_thw):
            n = t * h * w
            frames = pixel_values[start : start + n].reshape(t, h * w, -1)
            start += n
            feats = self.multi_modal_projector(
                self.vision_tower(frames.astype(dtype), h, w)
            )
            out.append(feats.reshape(-1, feats.shape[-1]))
        return mx.concatenate(out, axis=0)

    def embed_with_images(
        self, input_ids: mx.array, pixel_values: mx.array, grid_thw
    ) -> mx.array:
        """Token embeddings [1, L, H] with the image tokens' rows replaced by
        the image features, in order."""
        embeds = self.language_model.model.embed_tokens(input_ids)
        features = self.image_features(pixel_values, grid_thw)
        mask = (input_ids == self.args.image_token_id)[0]
        positions = mx.array(
            [i for i, m in enumerate(mask.tolist()) if m], dtype=mx.int32
        )
        if positions.shape[0] != features.shape[0]:
            raise ValueError(
                f"{positions.shape[0]} image tokens for {features.shape[0]} image features"
            )
        return embeds.at[0, positions].add(
            features.astype(embeds.dtype) - embeds[0, positions]
        )

    def sanitize(self, weights):
        text, other = {}, {}
        for key, value in weights.items():
            key = key.removeprefix("model.")
            if key.startswith("lm_head"):
                continue
            if key.startswith("language_model."):
                key = key.removeprefix("language_model.").removeprefix("model.")
                text["model." + key] = value
                continue
            if self.vision_tower is None:
                continue
            # PyTorch depthwise kernel [D, 1, kh, kw] -> MLX [D, kh, kw, 1].
            if key.endswith("spatial_conv.weight") and value.shape[1] == 1:
                value = value.transpose(0, 2, 3, 1)
            other[key] = value
        out = {
            "language_model." + k: v
            for k, v in self.language_model.sanitize(text).items()
        }
        out.update(other)
        return out

    @property
    def layers(self):
        return self.language_model.model.layers

    def make_cache(self):
        return self.language_model.make_cache()
