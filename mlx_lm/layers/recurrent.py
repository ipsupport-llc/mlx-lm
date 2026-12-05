# Copyright © 2026 Apple Inc.

"""Recurrent-layer helpers under upstream's mlx_lm.layers layout.

The fork keeps them in mlx_lm.models.base and mlx_lm.models.gated_delta;
ported models import them here.
"""

from mlx_lm.models.base import create_ssm_mask  # noqa: F401
from mlx_lm.models.gated_delta import (  # noqa: F401
    gated_delta_update,
    normalize_qk,
)
