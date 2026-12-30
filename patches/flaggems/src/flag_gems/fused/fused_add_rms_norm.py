# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import math

import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["eps"])
def fused_add_rms_norm_kernel(
    input_ptr,  # pointer to the input
    residual_ptr,  # pointer to the residual
    w_ptr,  # pointer to the weights
    in_stride_r,  # how much to increase the pointer when moving by 1 row
    in_stride_c,  # how much to increase the pointer when moving by 1 col
    r_stride_r,  # how much to increase the pointer when moving by 1 row
    r_stride_c,  # how much to increase the pointer when moving by 1 col
    N,  # number of columns in in_ptr
    eps,  # epsilon to avoid division by zero
    BLOCK_SIZE: tl.constexpr,
):
    if tl.constexpr(input_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        input_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = input_ptr.dtype.element_ty

    pid = ext.program_id(0)
    input_ptr += pid * in_stride_r
    residual_ptr += pid * r_stride_r

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(
        input_ptr + cols * in_stride_c, mask, other=0.0, eviction_policy="evict_first"
    ).to(cdtype)
    r = tl.load(
        residual_ptr + cols * r_stride_c, mask, other=0.0, eviction_policy="evict_first"
    ).to(cdtype)

    x = x + r
    # Write updated residual back in-place
    tl.store(residual_ptr + cols * r_stride_c, x.to(residual_ptr.dtype.element_ty), mask=mask)

    var = tl.sum(x * x, axis=0) / N
    rrms = tl.math.rsqrt(var + eps)

    w = tl.load(w_ptr + cols, mask=mask, other=0.0, cache_modifier=".ca")
    x_normed = (x * rrms).to(input_ptr.dtype.element_ty)
    y = x_normed * w
    tl.store(input_ptr + cols * in_stride_c, y, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["eps"])
def fused_add_rms_norm_persistent_kernel(
    input_ptr,  # pointer to the input
    residual_ptr,  # pointer to the residual
    w_ptr,  # pointer to the weights
    in_stride_r,
    r_stride_r,
    M,  # total rows
    N,  # number of columns
    eps,
    BLOCK_SIZE: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    """Multi-row persistent kernel that pins weight `w` once per CTA across prefill tokens."""
    if tl.constexpr(input_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        input_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = input_ptr.dtype.element_ty

    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    # Load weight vector once and reuse across all ROWS_PER_CTA rows in registers.
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)

    base_row = pid * ROWS_PER_CTA
    for r_off in tl.static_range(ROWS_PER_CTA):
        row = base_row + r_off
        if row < M:
            in_row = input_ptr + row.to(tl.int64) * in_stride_r + cols
            res_row = residual_ptr + row.to(tl.int64) * r_stride_r + cols
            x = tl.load(in_row, mask=mask, other=0.0, eviction_policy="evict_first").to(cdtype)
            r = tl.load(res_row, mask=mask, other=0.0, eviction_policy="evict_first").to(cdtype)
            x = x + r
            tl.store(res_row, x.to(residual_ptr.dtype.element_ty), mask=mask)

            var = tl.sum(x * x, axis=0) / N
            rrms = tl.math.rsqrt(var + eps)
            x_normed = (x * rrms).to(input_ptr.dtype.element_ty)
            y = x_normed * w
            tl.store(in_row, y, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["eps"])
def fused_add_rms_norm_loop_kernel(
    input_ptr,  # pointer to the input
    residual_ptr,  # pointer to the residual
    w_ptr,  # pointer to the weights
    N,  # number of columns in in_ptr
    eps,  # epsilon to avoid division by zero
    BLOCK_SIZE: tl.constexpr,
):
    if tl.constexpr(input_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        input_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = input_ptr.dtype.element_ty

    pid = ext.program_id(0)
    row_start = pid * N

    # Pass 1: add residual and compute variance
    var_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    num_steps = tl.cdiv(N, BLOCK_SIZE)

    for step in range(0, num_steps):
        start_n = step * BLOCK_SIZE
        cols = start_n + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(input_ptr + row_start + cols, mask=mask, other=0.0).to(cdtype)
        r = tl.load(residual_ptr + row_start + cols, mask=mask, other=0.0).to(cdtype)
        x = x + r
        # write back to residual
        tl.store(residual_ptr + row_start + cols, x.to(residual_ptr.dtype.element_ty), mask=mask)
        var_acc += x * x

    var = tl.sum(var_acc) / N
    rrms = tl.math.rsqrt(var + eps)

    # Pass 2: normalize and write back to input
    for step in range(0, num_steps):
        start_n = step * BLOCK_SIZE
        cols = start_n + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        # Re-read from residual (which now has x+r)
        x = tl.load(residual_ptr + row_start + cols, mask=mask, other=0.0).to(cdtype)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)
        x_normed = (x * rrms).to(input_ptr.dtype.element_ty)
        y = x_normed * w
        tl.store(input_ptr + row_start + cols, y, mask=mask)


def fused_add_rms_norm(x, residual, normalized_shape, weight, eps=1e-5):
    """
    This function performs fused residual addition and RMS normalization **in-place**.
    Both `x` and `residual` tensors will be modified. Use with caution if these tensors
    are reused elsewhere or require gradients.
    """
    logger.debug(
        "GEMS FUSED_ADD_RMS_NORM FORWARD, [input shape]: %s, [residual shape]: %s, [weight shape]: %s",
        x.size(),
        residual.size(),
        weight.size(),
    )
    dim = x.ndim - len(normalized_shape)
    M = math.prod(x.shape[:dim])
    N = math.prod(normalized_shape)

    # Preserve in-place semantics without unnecessary copies when contiguous or 2D row-strided.
    copy_back = False
    if x.is_contiguous() and residual.is_contiguous():
        x_work, r_work = x, residual
        in_stride_r, r_stride_r = N, N
    elif (
        x.ndim == 2
        and residual.ndim == 2
        and len(normalized_shape) == 1
        and x.stride(-1) == 1
        and residual.stride(-1) == 1
    ):
        x_work, r_work = x, residual
        in_stride_r, r_stride_r = x.stride(0), residual.stride(0)
    else:
        x_work = x.contiguous()
        r_work = residual.contiguous()
        in_stride_r, r_stride_r = N, N
        copy_back = True

    if not weight.is_contiguous():
        weight = weight.contiguous()

    with torch_device_fn.device(x_work.device):
        if N <= 4096:
            BLOCK_SIZE = triton.next_power_of_2(N)
            num_warps = 8 if BLOCK_SIZE >= 2048 else 4
            if M > 256 and in_stride_r == N and r_stride_r == N:
                rows_per_cta = 4
                grid = (triton.cdiv(M, rows_per_cta),)
                fused_add_rms_norm_persistent_kernel[grid](
                    x_work,
                    r_work,
                    weight,
                    in_stride_r,
                    r_stride_r,
                    M,
                    N,
                    eps,
                    BLOCK_SIZE=BLOCK_SIZE,
                    ROWS_PER_CTA=rows_per_cta,
                    num_warps=num_warps,
                )
            else:
                fused_add_rms_norm_kernel[(M,)](
                    x_work,
                    r_work,
                    weight,
                    in_stride_r,
                    1,
                    r_stride_r,
                    1,
                    N,
                    eps,
                    BLOCK_SIZE=BLOCK_SIZE,
                    num_warps=num_warps,
                )
        else:
            BLOCK_SIZE = 1024
            fused_add_rms_norm_loop_kernel[(M,)](
                x_work, r_work, weight, N, eps, BLOCK_SIZE=BLOCK_SIZE
            )

    if copy_back:
        x.copy_(x_work)
        residual.copy_(r_work)
    return x, residual
