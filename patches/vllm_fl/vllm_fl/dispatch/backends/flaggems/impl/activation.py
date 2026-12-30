# Copyright (c) 2026 BAAI. All rights reserved.

"""
FlagGems activation operator implementations.
"""

from __future__ import annotations

import torch

_gems_silu_and_mul_packed = None
_gems_silu_and_mul = None
_gelu_and_mul = None


def silu_and_mul_flaggems(obj, x: torch.Tensor) -> torch.Tensor:
    """
    SiLU activation followed by element-wise multiplication using FlagGems.

    Uses the packed Triton path when available to avoid tensor slicing and
    @pointwise_dynamic stride/autograd overhead.
    """
    global _gems_silu_and_mul_packed, _gems_silu_and_mul
    if _gems_silu_and_mul_packed is None:
        import flag_gems.modules.activation as _act

        _gems_silu_and_mul_packed = getattr(_act, "gems_silu_and_mul_packed", False)
        _gems_silu_and_mul = _act.gems_silu_and_mul

    if _gems_silu_and_mul_packed:
        return _gems_silu_and_mul_packed(x)

    d = x.shape[-1] // 2
    return _gems_silu_and_mul(x[..., :d], x[..., d:])


def gelu_and_mul_flaggems(obj, x: torch.Tensor) -> torch.Tensor:
    """
    GELU activation followed by element-wise multiplication using FlagGems.
    """
    global _gelu_and_mul
    if _gelu_and_mul is None:
        from flag_gems.fused import gelu_and_mul

        _gelu_and_mul = gelu_and_mul

    approximate = getattr(obj, "approximate", "none") if obj is not None else "none"
    d = x.shape[-1] // 2
    return _gelu_and_mul(x[..., :d], x[..., d:], approximate)
