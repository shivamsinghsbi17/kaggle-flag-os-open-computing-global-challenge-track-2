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

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def silu_and_mul_kernel(x, y):
    x_fp32 = x.to(tl.float32)
    x_silu = tl.fdiv(x_fp32, (1.0 + tl.exp(-x_fp32)))
    return x_silu * y


@libentry()
@triton.jit
def silu_and_mul_packed_kernel(
    x_ptr,
    out_ptr,
    d,
    BLOCK_N: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    """Direct 2D coalesced SwiGLU kernel for packed [M, 2*d] tensors."""
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1)
    cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N)

    in_row = x_ptr + row * (2 * d)
    out_row = out_ptr + row * d

    if EVEN_D:
        gate = tl.load(in_row + cols, eviction_policy="evict_first").to(tl.float32)
        up = tl.load(in_row + d + cols, eviction_policy="evict_first").to(tl.float32)
        res = (gate * tl.sigmoid(gate)) * up
        tl.store(out_row + cols, res.to(out_ptr.dtype.element_ty))
    else:
        mask = cols < d
        gate = tl.load(
            in_row + cols, mask=mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        up = tl.load(
            in_row + d + cols, mask=mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        res = (gate * tl.sigmoid(gate)) * up
        tl.store(out_row + cols, res.to(out_ptr.dtype.element_ty), mask=mask)


@pointwise_dynamic(
    promotion_methods=[(0, 1, 2, "DEFAULT"), (0, 1, 2, "DEFAULT")], num_outputs=2
)
@triton.jit
def silu_and_mul_grad_kernel(x, y, dgrad):
    x_fp32 = x.to(tl.float32)
    sig = 1 / (1 + tl.exp(-x_fp32))
    x_silu = x_fp32 * sig
    d_x_silu = sig * (1 + x_fp32 * (1 - sig))
    dx = d_x_silu * dgrad * y
    dy = dgrad * x_silu
    return dx, dy


class SiluAndMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, B):
        ctx.save_for_backward(A, B)
        logger.debug("GEMS SILU AND MUL FORWARD")
        return silu_and_mul_kernel(A, B)

    def backward(ctx, grad_output):
        A, B = ctx.saved_tensors
        logger.debug("GEMS SILU AND MUL BACKWARD")
        grad_A, grad_B = silu_and_mul_grad_kernel(A, B, grad_output)
        return grad_A, grad_B


def silu_and_mul(A, B):
    if not torch.is_grad_enabled():
        return silu_and_mul_kernel(A, B)
    return SiluAndMul.apply(A, B)


def silu_and_mul_out(A, B, out):
    logger.debug("GEMS SILU AND MUL OUT")
    silu_and_mul_kernel(A, B, out0=out)
    return out


def silu_and_mul_packed(x: torch.Tensor) -> torch.Tensor:
    """Compute silu(x[..., :d]) * x[..., d:] directly on packed [..., 2*d] tensor.

    Bypasses slicing, autograd.Function, and @pointwise_dynamic stride inspection
    during inference while falling back cleanly for non-contiguous inputs.
    """
    two_d = x.shape[-1]
    d = two_d // 2
    if d == 0 or (two_d & 1) != 0:
        raise ValueError(f"Expected even last dimension for silu_and_mul_packed, got {x.shape}")

    if not x.is_contiguous() or torch.is_grad_enabled():
        return silu_and_mul(x[..., :d], x[..., d:])

    M = math.prod(x.shape[:-1]) if x.ndim > 1 else 1
    out = torch.empty((*x.shape[:-1], d), device=x.device, dtype=x.dtype)
    if M == 0:
        return out

    # Use smaller tile for small-M decode so SMs stay saturated across d (e.g. 6144 -> 12 blocks/row)
    BLOCK_N = 512 if M <= 128 else 1024
    if d < BLOCK_N:
        BLOCK_N = max(128, triton.next_power_of_2(d))
    num_warps = 4 if BLOCK_N <= 512 else 8
    grid = (M, triton.cdiv(d, BLOCK_N))

    with torch_device_fn.device(x.device):
        silu_and_mul_packed_kernel[grid](
            x,
            out,
            d,
            BLOCK_N=BLOCK_N,
            EVEN_D=(d % BLOCK_N == 0),
            num_warps=num_warps,
        )
    return out
