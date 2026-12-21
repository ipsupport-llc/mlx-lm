# Copyright © 2026 Apple Inc.

"""Image and video processor of Muse Glimmer: the reference processors'
frame sampling, resize and patch layout in numpy and PIL, without torch."""

import itertools
import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

IMAGE_START = "<|image_start|>"
IMAGE_PATCH = "<|patch|>"
IMAGE_END = "<|image_end|>"
VIDEO_START = "<|vid_start|>"
VIDEO_PATCH = "<|video|>"
VIDEO_SEP = "<|vid_frame_separator|>"
VIDEO_END = "<|vid_end|>"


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


def sample_frame_indices(
    total: int, native_fps: float, fps: float, max_frames: int, temporal: int
) -> list:
    """Frames to read: `fps` per second of video, at most `max_frames`, a
    multiple of `temporal`, evenly spaced (float64 linspace, truncated), as
    the reference (vLLM's 1.5 sampling, llama.cpp's MuseGlimmer video)."""
    n = int(total * fps / native_fps) if native_fps > 0 else total
    n = min(max(temporal, n), max_frames, total)
    n = max(temporal, (n // temporal) * temporal)
    return np.linspace(0, total - 1, n, dtype=np.float64).astype(np.int64).tolist()


@dataclass(frozen=True)
class VideoProcessor:
    patch_size: int = 14
    merge_size: int = 2
    temporal_patch_size: int = 2
    max_video_frame_tokens: int = 256
    num_frames: int = 600
    fps: float = 2.0
    # Glimmer 1.5: 4 (2 x 2 average pool of each frame's features).
    video_compression_ratio: int = 1
    image_mean: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: Tuple[float, float, float] = (0.5, 0.5, 0.5)

    @classmethod
    def from_config(cls, processor_config: dict, vision_config: dict = None):
        """From processor_config.json (its video_processor part); the
        compression ratio from the vision config when it has one."""
        cfg = processor_config.get("video_processor", processor_config)
        kwargs = {}
        for k in (
            "patch_size",
            "merge_size",
            "temporal_patch_size",
            "max_video_frame_tokens",
            "num_frames",
            "video_compression_ratio",
        ):
            if k in cfg:
                kwargs[k] = int(cfg[k])
        if "fps" in cfg:
            kwargs["fps"] = float(cfg["fps"])
        for k in ("image_mean", "image_std"):
            if k in cfg:
                kwargs[k] = tuple(float(v) for v in cfg[k])
        if vision_config and vision_config.get("video_compression_ratio"):
            kwargs["video_compression_ratio"] = int(
                vision_config["video_compression_ratio"]
            )
        return cls(**kwargs)

    @property
    def pool_factor(self) -> int:
        return math.isqrt(self.video_compression_ratio)

    def frame_grid(self, height: int, width: int) -> Tuple[int, int]:
        """The resize target (height, width) of every frame: at most
        max_video_frame_tokens tokens per frame pair after the merge and
        the pooling."""
        return smart_resize(
            height,
            width,
            self.patch_size * self.merge_size * self.pool_factor,
            self.max_video_frame_tokens,
        )

    def preprocess(
        self, frames: list, frame_indices: list, native_fps: float
    ) -> Tuple[np.ndarray, np.ndarray, list]:
        """Sampled RGB frames [H, W, 3] (uint8) and their indices in the
        video -> patches [t * gh * gw, temporal * 3 * patch * patch], the
        grid (t, gh, gw) with t frame pairs, and each pair's start time in
        seconds. An odd frame count repeats the last frame."""
        from PIL import Image

        tp, p = self.temporal_patch_size, self.patch_size
        frames, frame_indices = list(frames), list(frame_indices)
        while len(frames) % tp:
            frames.append(frames[-1])
            frame_indices.append(frame_indices[-1])
        height, width = frames[0].shape[:2]
        th, tw = self.frame_grid(height, width)
        out = []
        for f in frames:
            if f.shape[:2] != (th, tw):
                f = np.asarray(
                    Image.fromarray(f).resize((tw, th), Image.Resampling.LANCZOS)
                )
            out.append(f)
        x = np.stack(out).astype(np.float32) / 255.0
        x = (x - np.array(self.image_mean, np.float32)) / np.array(
            self.image_std, np.float32
        )
        t, gh, gw = len(out) // tp, th // p, tw // p
        # [t, tp, gh, p, gw, p, C] -> [t, gh, gw, tp, C, p, p]: each patch
        # laid out (temporal, channel, row, column), as for images.
        x = x.reshape(t, tp, gh, p, gw, p, 3).transpose(0, 2, 4, 1, 6, 3, 5)
        patches = np.ascontiguousarray(x.reshape(t * gh * gw, -1))
        fps = native_fps if native_fps > 0 else self.fps
        times = [frame_indices[g * tp] / fps for g in range(t)]
        return patches, np.array([t, gh, gw]), times

    def tokens_per_pair(self, grid: np.ndarray) -> int:
        return int(grid[1] * grid[2]) // (
            self.merge_size**2 * self.video_compression_ratio
        )
