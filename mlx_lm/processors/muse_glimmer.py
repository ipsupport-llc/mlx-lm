# Copyright © 2026 Apple Inc.

"""Image processor of Muse Glimmer: the reference image processor's resize
and patch layout in numpy and PIL, without torch."""

import itertools
import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

IMAGE_START = "<|image_start|>"
IMAGE_PATCH = "<|patch|>"
IMAGE_END = "<|image_end|>"


def smart_resize(
    height: int, width: int, patch_size: int, max_tokens: int
) -> Tuple[int, int]:
    """The resize target (height, width): the whole-patch grid closest to the
    image's aspect ratio with at most `max_tokens` patches."""
    ideal_h = height / patch_size
    ideal_w = width / patch_size
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = (max_tokens / ratio) ** 0.5
        ideal_w = ideal_h * ratio
    # The reference's candidate order (a list of a set), so ties go the same
    # way.
    candidates = list(
        set(
            itertools.product(
                [math.floor(ideal_h), math.ceil(ideal_h)],
                [math.floor(ideal_w), math.ceil(ideal_w)],
            )
        )
    )
    candidates = [
        (h, w) for h, w in candidates if h >= 1 and w >= 1 and h * w <= max_tokens
    ]
    if not candidates:
        candidates = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    h, w = min(candidates, key=lambda g: abs(g[0] / g[1] - height / width))
    return h * patch_size, w * patch_size


@dataclass(frozen=True)
class Processor:
    patch_size: int = 14
    merge_size: int = 2
    temporal_patch_size: int = 2
    max_image_tokens: int = 4096
    image_mean: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: Tuple[float, float, float] = (0.5, 0.5, 0.5)

    @classmethod
    def from_config(cls, processor_config: dict) -> "Processor":
        """From processor_config.json (its image_processor part)."""
        cfg = processor_config.get("image_processor", processor_config)
        fields = (
            "patch_size",
            "merge_size",
            "temporal_patch_size",
            "max_image_tokens",
        )
        kwargs = {k: int(cfg[k]) for k in fields if k in cfg}
        for k in ("image_mean", "image_std"):
            if k in cfg:
                kwargs[k] = tuple(float(v) for v in cfg[k])
        return cls(**kwargs)

    def preprocess_image(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """An RGB image [H, W, 3] (uint8) -> its patches
        [grid_h * grid_w, temporal * 3 * patch * patch] in row-major patch
        order, and its grid (1, grid_h, grid_w). The image gives
        grid_h * grid_w / merge_size**2 image tokens."""
        from PIL import Image

        p, m = self.patch_size, self.merge_size
        height, width = image.shape[:2]
        # max_image_tokens counts merged tokens, so the grid is in merged
        # patches.
        th, tw = smart_resize(height, width, p * m, self.max_image_tokens)
        if (th, tw) != (height, width):
            image = np.asarray(
                Image.fromarray(image).resize((tw, th), Image.Resampling.LANCZOS)
            )
        x = image.astype(np.float32) / 255.0
        x = (x - np.array(self.image_mean, np.float32)) / np.array(
            self.image_std, np.float32
        )
        gh, gw = th // p, tw // p
        # [gh, p, gw, p, C] -> [gh, gw, C, p, p]; each patch's frame repeated
        # over the temporal axis, laid out (temporal, channel, row, column).
        x = x.reshape(gh, p, gw, p, 3).transpose(0, 2, 4, 1, 3)
        x = np.broadcast_to(x[:, :, None], (gh, gw, self.temporal_patch_size, 3, p, p))
        patches = x.reshape(gh * gw, -1)
        return np.ascontiguousarray(patches), np.array([1, gh, gw])
