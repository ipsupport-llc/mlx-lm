# Copyright © 2026 Apple Inc.

"""Attention helpers under upstream's mlx_lm.layers layout.

The fork keeps them in mlx_lm.models.base; ported models import them here.
"""

from mlx_lm.models.base import (  # noqa: F401
    create_attention_mask,
    create_causal_mask,
    quantized_scaled_dot_product_attention,
    scaled_dot_product_attention,
)
