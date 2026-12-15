# Copyright © 2026 Apple Inc.

# LFM3-VL image encoder: a linear patchifier over (temporal x 16 x 16) RGB
# patches, then a stack of gated depthwise 3x3 convolutions and
# bidirectional grouped-query attention layers with axial 2D RoPE, over the
# patches of each frame; and the MLP projector that merges each 2 x 2 block
# of vision tokens into one language token. Written after the checkpoint's
# modeling_lfm3_vl.py.
#
# Patches arrive in merge-block order (as the image processor emits them):
# for each 2 x 2 block of the patch grid, row by row, its four patches row by
# row. The projector relies on it; the convolution reorders to raster and
# back.

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn


@dataclass
class VisionConfig:
    hidden_size: int = 1024
    intermediate_size: int = 2560
    num_hidden_layers: int = 14
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    in_channels: int = 3
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    conv_kernel_size: int = 3
    norm_eps: float = 1e-5
    layer_types: Optional[List[str]] = None
    rope_parameters: dict = field(
        default_factory=lambda: {"rope_theta": 1_000_000.0, "rope_type": "axial"}
    )

    def __post_init__(self):
        if self.layer_types is None:
            self.layer_types = [
                "full_attention" if i % 2 == 0 and i > 0 else "conv"
                for i in range(self.num_hidden_layers)
            ]
        if self.rope_parameters.get("rope_type", "axial") != "axial":
            raise ValueError(
                f"LFM3-VL vision supports only axial RoPE, not {self.rope_parameters['rope_type']}"
            )

    @classmethod
    def from_dict(cls, params: dict) -> "VisionConfig":
        names = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in params.items() if k in names})


def block_positions(h: int, w: int, merge: int) -> Tuple[mx.array, mx.array]:
    """Row and column of each patch of an h x w grid, in merge-block order."""
    rows = mx.arange(h)[:, None] * mx.ones((1, w), dtype=mx.int32)
    cols = mx.ones((h, 1), dtype=mx.int32) * mx.arange(w)[None, :]

    def order(a):
        a = a.reshape(h // merge, merge, w // merge, merge).transpose(0, 2, 1, 3)
        return a.reshape(-1)

    return order(rows), order(cols)


def to_raster(x: mx.array, h: int, w: int, merge: int) -> mx.array:
    """[F, h * w, D] in merge-block order -> [F, h, w, D]."""
    f, _, d = x.shape
    x = x.reshape(f, h // merge, w // merge, merge, merge, d)
    return x.transpose(0, 1, 3, 2, 4, 5).reshape(f, h, w, d)


def from_raster(x: mx.array, merge: int) -> mx.array:
    """[F, h, w, D] -> [F, h * w, D] in merge-block order."""
    f, h, w, d = x.shape
    x = x.reshape(f, h // merge, merge, w // merge, merge, d)
    return x.transpose(0, 1, 3, 2, 4, 5).reshape(f, h * w, d)


class AxialRope(nn.Module):
    """cos / sin over the whole head: the first quarter of the frequencies
    turns with the row, the second with the column, and the halves repeat
    (rotate-half layout)."""

    def __init__(self, config: VisionConfig):
        super().__init__()
        head_dim = config.hidden_size // config.num_attention_heads
        spatial = head_dim // 2
        base = config.rope_parameters["rope_theta"]
        self._inv_freq = 1.0 / (
            base ** (mx.arange(0, spatial, 2, dtype=mx.float32) / spatial)
        )

    def __call__(self, rows: mx.array, cols: mx.array) -> Tuple[mx.array, mx.array]:
        fh = rows.astype(mx.float32)[:, None] * self._inv_freq
        fw = cols.astype(mx.float32)[:, None] * self._inv_freq
        hw = mx.concatenate([fh, fw], axis=-1)
        freqs = mx.concatenate([hw, hw], axis=-1)  # [L, head_dim]
        return mx.cos(freqs), mx.sin(freqs)


def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


class Attention(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        dim = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = dim // self.n_heads
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
        self.q_layernorm = nn.RMSNorm(self.head_dim, eps=config.norm_eps)
        self.k_layernorm = nn.RMSNorm(self.head_dim, eps=config.norm_eps)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        f, length, _ = x.shape
        q = self.q_layernorm(self.q_proj(x).reshape(f, length, self.n_heads, -1))
        k = self.k_layernorm(self.k_proj(x).reshape(f, length, self.n_kv_heads, -1))
        v = self.v_proj(x).reshape(f, length, self.n_kv_heads, -1)
        cos, sin = cos[:, None, :], sin[:, None, :]
        dtype = q.dtype
        q32, k32 = q.astype(mx.float32), k.astype(mx.float32)
        q = (q32 * cos + _rotate_half(q32) * sin).astype(dtype)
        k = (k32 * cos + _rotate_half(k32) * sin).astype(dtype)
        q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return self.out_proj(out.transpose(0, 2, 1, 3).reshape(f, length, -1))


class Conv(nn.Module):
    """Gated depthwise 2D convolution over the patch grid of each frame."""

    def __init__(self, config: VisionConfig):
        super().__init__()
        dim = config.hidden_size
        self.merge = config.spatial_merge_size
        self.in_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.spatial_conv = nn.Conv2d(
            dim,
            dim,
            kernel_size=config.conv_kernel_size,
            padding=config.conv_kernel_size // 2,
            groups=dim,
            bias=False,
        )
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def __call__(self, x: mx.array, h: int, w: int) -> mx.array:
        b, c, xx = mx.split(self.in_proj(x), 3, axis=-1)
        grid = to_raster(b * xx, h, w, self.merge)
        conv = from_raster(self.spatial_conv(grid), self.merge)
        return self.out_proj(c * conv)


class MLP(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.w1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.w3 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class Layer(nn.Module):
    def __init__(self, config: VisionConfig, layer_type: str):
        super().__init__()
        self.is_attention = layer_type == "full_attention"
        if self.is_attention:
            self.self_attn = Attention(config)
        else:
            self.conv = Conv(config)
        self.feed_forward = MLP(config)
        self.operator_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ffn_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)

    def __call__(self, x, h, w, cos, sin):
        y = self.operator_norm(x)
        y = self.self_attn(y, cos, sin) if self.is_attention else self.conv(y, h, w)
        x = x + y
        return x + self.feed_forward(self.ffn_norm(x))


class VisionModel(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.config = config
        patch_dim = (
            config.in_channels * config.temporal_patch_size * config.patch_size**2
        )
        self.patchifier = nn.Linear(patch_dim, config.hidden_size, bias=False)
        self.embedding_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.rope = AxialRope(config)
        self.layers = [Layer(config, t) for t in config.layer_types]

    def __call__(self, patches: mx.array, h: int, w: int) -> mx.array:
        """Frames of one h x w patch grid, [F, h * w, patch_dim] in
        merge-block order -> [F, h * w, hidden]."""
        x = self.embedding_norm(self.patchifier(patches))
        cos, sin = self.rope(*block_positions(h, w, self.config.spatial_merge_size))
        for layer in self.layers:
            x = layer(x, h, w, cos, sin)
        return x


class Projector(nn.Module):
    """LayerNorm, then each run of merge**2 tokens (one 2 x 2 block)
    concatenated into one row, then a two-layer GELU MLP."""

    def __init__(
        self,
        vision_dim: int,
        text_dim: int,
        hidden: int,
        merge: int,
        bias: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.group = merge * merge
        self.layer_norm = nn.LayerNorm(vision_dim, eps=eps)
        self.linear_1 = nn.Linear(vision_dim * self.group, hidden, bias=bias)
        self.linear_2 = nn.Linear(hidden, text_dim, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.layer_norm(x)
        x = x.reshape(*x.shape[:-2], x.shape[-2] // self.group, -1)
        return self.linear_2(nn.gelu(self.linear_1(x)))
