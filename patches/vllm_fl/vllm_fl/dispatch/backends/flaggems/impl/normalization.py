# Copyright (c) 2026 BAAI. All rights reserved.

"""
FlagGems normalization operator implementations.
"""

from __future__ import annotations

from typing import Optional, Union

import torch

_gems_rms_forward = None


def rms_norm_flaggems(
    obj,
    x: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """
    RMS normalization using FlagGems.

    Args:
        obj: The calling obj (e.g., RMSNorm layer)
        x: Input tensor
        residual: Optional residual tensor

    Returns:
        Normalized tensor, or tuple of (normalized, residual) if residual is provided
    """
    global _gems_rms_forward
    if _gems_rms_forward is None:
        from flag_gems.modules.normalization import gems_rms_forward

        _gems_rms_forward = gems_rms_forward

    return _gems_rms_forward(x, residual, obj.weight, obj.variance_epsilon)
