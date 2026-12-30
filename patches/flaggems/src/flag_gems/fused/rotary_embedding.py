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
from typing import Optional

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def apply_rotary_pos_emb_neox_2d_inplace_kernel(
    q_ptr,  # (n_tokens, q_heads, head_dim)
    k_ptr,  # (n_tokens, k_heads, head_dim)
    cos_ptr,  # (max_seq_len, half_dim)
    sin_ptr,  # (max_seq_len, half_dim)
    pos_ptr,  # (n_tokens,) or None
    q_stride_s,
    q_stride_h,
    k_stride_s,
    k_stride_h,
    p_stride_s,
    cos_stride_s,
    sin_stride_s,
    seq_len,
    NUM_Q_HEADS: tl.constexpr,
    HALF_DIM: tl.constexpr,
    PADDED_HALF_DIM: tl.constexpr,
    EVEN_HALF: tl.constexpr,
):
    """2D head-parallel split-half NeoX RoPE in-place kernel (50% fewer loads/regs)."""
    s_id = tl.program_id(0).to(tl.int64)
    h_id = tl.program_id(1)

    if pos_ptr is None:
        pos_id = (s_id % seq_len).to(tl.int64)
    else:
        pos_id = tl.load(pos_ptr + s_id * p_stride_s).to(tl.int64)

    cols = tl.arange(0, PADDED_HALF_DIM)
    c_off = pos_id * cos_stride_s + cols
    s_off = pos_id * sin_stride_s + cols

    if EVEN_HALF:
        cos = tl.load(cos_ptr + c_off, cache_modifier=".ca").to(tl.float32)
        sin = tl.load(sin_ptr + s_off, cache_modifier=".ca").to(tl.float32)
    else:
        mask = cols < HALF_DIM
        cos = tl.load(cos_ptr + c_off, mask=mask, other=0.0, cache_modifier=".ca").to(tl.float32)
        sin = tl.load(sin_ptr + s_off, mask=mask, other=0.0, cache_modifier=".ca").to(tl.float32)

    if h_id < NUM_Q_HEADS:
        q_base = q_ptr + s_id * q_stride_s + h_id.to(tl.int64) * q_stride_h
        if EVEN_HALF:
            x0 = tl.load(q_base + cols).to(tl.float32)
            x1 = tl.load(q_base + HALF_DIM + cols).to(tl.float32)
            y0 = (x0 * cos - x1 * sin).to(q_ptr.dtype.element_ty)
            y1 = (x1 * cos + x0 * sin).to(q_ptr.dtype.element_ty)
            tl.store(q_base + cols, y0)
            tl.store(q_base + HALF_DIM + cols, y1)
        else:
            mask = cols < HALF_DIM
            x0 = tl.load(q_base + cols, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(q_base + HALF_DIM + cols, mask=mask, other=0.0).to(tl.float32)
            y0 = (x0 * cos - x1 * sin).to(q_ptr.dtype.element_ty)
            y1 = (x1 * cos + x0 * sin).to(q_ptr.dtype.element_ty)
            tl.store(q_base + cols, y0, mask=mask)
            tl.store(q_base + HALF_DIM + cols, y1, mask=mask)
    else:
        k_h = (h_id - NUM_Q_HEADS).to(tl.int64)
        k_base = k_ptr + s_id * k_stride_s + k_h * k_stride_h
        if EVEN_HALF:
            x0 = tl.load(k_base + cols).to(tl.float32)
            x1 = tl.load(k_base + HALF_DIM + cols).to(tl.float32)
            y0 = (x0 * cos - x1 * sin).to(k_ptr.dtype.element_ty)
            y1 = (x1 * cos + x0 * sin).to(k_ptr.dtype.element_ty)
            tl.store(k_base + cols, y0)
            tl.store(k_base + HALF_DIM + cols, y1)
        else:
            mask = cols < HALF_DIM
            x0 = tl.load(k_base + cols, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(k_base + HALF_DIM + cols, mask=mask, other=0.0).to(tl.float32)
            y0 = (x0 * cos - x1 * sin).to(k_ptr.dtype.element_ty)
            y1 = (x1 * cos + x0 * sin).to(k_ptr.dtype.element_ty)
            tl.store(k_base + cols, y0, mask=mask)
            tl.store(k_base + HALF_DIM + cols, y1, mask=mask)


@libentry()
@triton.jit
def apply_rotary_pos_emb_neox_2d_kernel(
    oq_ptr,
    ok_ptr,
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    q_stride_s,
    q_stride_h,
    k_stride_s,
    k_stride_h,
    oq_stride_s,
    oq_stride_h,
    ok_stride_s,
    ok_stride_h,
    p_stride_s,
    cos_stride_s,
    sin_stride_s,
    seq_len,
    NUM_Q_HEADS: tl.constexpr,
    HALF_DIM: tl.constexpr,
    PADDED_HALF_DIM: tl.constexpr,
    EVEN_HALF: tl.constexpr,
):
    """2D head-parallel split-half NeoX RoPE out-of-place kernel."""
    s_id = tl.program_id(0).to(tl.int64)
    h_id = tl.program_id(1)

    if pos_ptr is None:
        pos_id = (s_id % seq_len).to(tl.int64)
    else:
        pos_id = tl.load(pos_ptr + s_id * p_stride_s).to(tl.int64)

    cols = tl.arange(0, PADDED_HALF_DIM)
    c_off = pos_id * cos_stride_s + cols
    s_off = pos_id * sin_stride_s + cols

    if EVEN_HALF:
        cos = tl.load(cos_ptr + c_off, cache_modifier=".ca").to(tl.float32)
        sin = tl.load(sin_ptr + s_off, cache_modifier=".ca").to(tl.float32)
    else:
        mask = cols < HALF_DIM
        cos = tl.load(cos_ptr + c_off, mask=mask, other=0.0, cache_modifier=".ca").to(tl.float32)
        sin = tl.load(sin_ptr + s_off, mask=mask, other=0.0, cache_modifier=".ca").to(tl.float32)

    if h_id < NUM_Q_HEADS:
        q_in = q_ptr + s_id * q_stride_s + h_id.to(tl.int64) * q_stride_h
        q_out = oq_ptr + s_id * oq_stride_s + h_id.to(tl.int64) * oq_stride_h
        if EVEN_HALF:
            x0 = tl.load(q_in + cols).to(tl.float32)
            x1 = tl.load(q_in + HALF_DIM + cols).to(tl.float32)
            y0 = (x0 * cos - x1 * sin).to(oq_ptr.dtype.element_ty)
            y1 = (x1 * cos + x0 * sin).to(oq_ptr.dtype.element_ty)
            tl.store(q_out + cols, y0)
            tl.store(q_out + HALF_DIM + cols, y1)
        else:
            mask = cols < HALF_DIM
            x0 = tl.load(q_in + cols, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(q_in + HALF_DIM + cols, mask=mask, other=0.0).to(tl.float32)
            y0 = (x0 * cos - x1 * sin).to(oq_ptr.dtype.element_ty)
            y1 = (x1 * cos + x0 * sin).to(oq_ptr.dtype.element_ty)
            tl.store(q_out + cols, y0, mask=mask)
            tl.store(q_out + HALF_DIM + cols, y1, mask=mask)
    else:
        k_h = (h_id - NUM_Q_HEADS).to(tl.int64)
        k_in = k_ptr + s_id * k_stride_s + k_h * k_stride_h
        k_out = ok_ptr + s_id * ok_stride_s + k_h * ok_stride_h
        if EVEN_HALF:
            x0 = tl.load(k_in + cols).to(tl.float32)
            x1 = tl.load(k_in + HALF_DIM + cols).to(tl.float32)
            y0 = (x0 * cos - x1 * sin).to(ok_ptr.dtype.element_ty)
            y1 = (x1 * cos + x0 * sin).to(ok_ptr.dtype.element_ty)
            tl.store(k_out + cols, y0)
            tl.store(k_out + HALF_DIM + cols, y1)
        else:
            mask = cols < HALF_DIM
            x0 = tl.load(k_in + cols, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(k_in + HALF_DIM + cols, mask=mask, other=0.0).to(tl.float32)
            y0 = (x0 * cos - x1 * sin).to(ok_ptr.dtype.element_ty)
            y1 = (x1 * cos + x0 * sin).to(ok_ptr.dtype.element_ty)
            tl.store(k_out + cols, y0, mask=mask)
            tl.store(k_out + HALF_DIM + cols, y1, mask=mask)


@libentry()
@triton.jit
def apply_rotary_pos_emb_kernel(
    oq_ptr,
    ok_ptr,
    q_ptr,  # (n_tokens, q_heads, head_dim)
    k_ptr,  # (n_tokens, k_heads, head_dim)
    cos_ptr,  # (max_seq_len, dim // 2)
    sin_ptr,  # (max_seq_len, dim // 2)
    pos_ptr,  # (n_tokens, )
    q_stride_s,
    q_stride_h,
    q_stride_d,
    k_stride_s,
    k_stride_h,
    k_stride_d,
    oq_stride_s,
    oq_stride_h,
    oq_stride_d,
    ok_stride_s,
    ok_stride_h,
    ok_stride_d,
    p_stride_s,
    cos_stride_s,
    sin_stride_s,
    seq_len,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PADDED_HEAD_DIM: tl.constexpr,
    ROTARY_INTERLEAVED: tl.constexpr,
    MAX_POSITION_EMBEDDINGS: tl.constexpr,
):
    s_id = ext.program_id(0)

    if pos_ptr is None:
        pos_id = s_id % seq_len
    else:
        pos_ptr += s_id * p_stride_s
        pos_id = tl.load(pos_ptr)
    cos_ptr += pos_id * cos_stride_s
    sin_ptr += pos_id * sin_stride_s

    # note: set TRITON_DEBUG=1 to enable this check
    tl.device_assert(pos_id < MAX_POSITION_EMBEDDINGS, "position id out of bound")

    ordered_block = tl.arange(0, PADDED_HEAD_DIM)
    mask = ordered_block < HEAD_DIM
    if ROTARY_INTERLEAVED:
        odd_mask = ordered_block % 2 == 0
        rotated_block = tl.where(odd_mask, ordered_block + 1, ordered_block - 1)
        sin_cos_block = ordered_block // 2
        cos = tl.load(cos_ptr + sin_cos_block, mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(sin_ptr + sin_cos_block, mask=mask, other=0.0).to(tl.float32)
        sin = tl.where(odd_mask, -sin, sin)
    else:
        rotated_block = (ordered_block + HEAD_DIM // 2) % HEAD_DIM
        sin_cos_block = ordered_block % (HEAD_DIM // 2)
        cos = tl.load(cos_ptr + sin_cos_block, mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(sin_ptr + sin_cos_block, mask=mask, other=0.0).to(tl.float32)
        sin = tl.where(rotated_block < HEAD_DIM // 2, sin, -sin)

    oq_ptr += s_id * oq_stride_s
    q_ptr += s_id * q_stride_s

    for off_h in range(0, NUM_Q_HEADS):
        ordered_cols = off_h * q_stride_h + (ordered_block * q_stride_d)
        rotated_cols = off_h * q_stride_h + (rotated_block * q_stride_d)
        output_offs = off_h * oq_stride_h + (ordered_block * oq_stride_d)

        q = tl.load(q_ptr + ordered_cols, mask=mask, other=0.0)
        rotated_q = tl.load(q_ptr + rotated_cols, mask=mask, other=0.0)
        y = q * cos + rotated_q * sin
        tl.store(oq_ptr + output_offs, y, mask=mask)

    ok_ptr += s_id * ok_stride_s
    k_ptr += s_id * k_stride_s

    for off_h in range(0, NUM_K_HEADS):
        ordered_cols = off_h * k_stride_h + (ordered_block * k_stride_d)
        rotated_cols = off_h * k_stride_h + (rotated_block * k_stride_d)
        output_offs = off_h * ok_stride_h + (ordered_block * ok_stride_d)

        k = tl.load(k_ptr + ordered_cols, mask=mask, other=0.0)
        rotated_k = tl.load(k_ptr + rotated_cols, mask=mask, other=0.0)
        y = k * cos + rotated_k * sin
        tl.store(ok_ptr + output_offs, y, mask=mask)


@libentry()
@triton.jit
def apply_rotary_pos_emb_inplace_kernel(
    q_ptr,  # (n_tokens, q_heads, head_dim)
    k_ptr,  # (n_tokens, k_heads, head_dim)
    cos_ptr,  # (max_seq_len, dim // 2)
    sin_ptr,  # (max_seq_len, dim // 2)
    pos_ptr,  # (n_tokens, )
    q_stride_s,
    q_stride_h,
    q_stride_d,
    k_stride_s,
    k_stride_h,
    k_stride_d,
    p_stride_s,
    cos_stride_s,
    sin_stride_s,
    seq_len,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PADDED_HEAD_DIM: tl.constexpr,
    ROTARY_INTERLEAVED: tl.constexpr,
    MAX_POSITION_EMBEDDINGS: tl.constexpr,
):
    s_id = ext.program_id(0)

    if pos_ptr is None:
        pos_id = s_id % seq_len
    else:
        pos_ptr += s_id * p_stride_s
        pos_id = tl.load(pos_ptr)
    cos_ptr += pos_id * cos_stride_s
    sin_ptr += pos_id * sin_stride_s

    # note: set TRITON_DEBUG=1 to enable this check
    tl.device_assert(pos_id < MAX_POSITION_EMBEDDINGS, "position id out of bound")

    ordered_block = tl.arange(0, PADDED_HEAD_DIM)
    mask = ordered_block < HEAD_DIM
    if ROTARY_INTERLEAVED:
        odd_mask = ordered_block % 2 == 0
        rotated_block = tl.where(odd_mask, ordered_block + 1, ordered_block - 1)
        sin_cos_block = ordered_block // 2
        cos = tl.load(cos_ptr + sin_cos_block, mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(sin_ptr + sin_cos_block, mask=mask, other=0.0).to(tl.float32)
        sin = tl.where(odd_mask, -sin, sin)
    else:
        rotated_block = (ordered_block + HEAD_DIM // 2) % HEAD_DIM
        sin_cos_block = ordered_block % (HEAD_DIM // 2)
        cos = tl.load(cos_ptr + sin_cos_block, mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(sin_ptr + sin_cos_block, mask=mask, other=0.0).to(tl.float32)
        sin = tl.where(rotated_block < HEAD_DIM // 2, sin, -sin)

    q_ptr += s_id * q_stride_s

    for off_h in range(0, NUM_Q_HEADS):
        ordered_cols = off_h * q_stride_h + (ordered_block * q_stride_d)
        rotated_cols = off_h * q_stride_h + (rotated_block * q_stride_d)

        q = tl.load(q_ptr + ordered_cols, mask=mask, other=0.0)
        rotated_q = tl.load(q_ptr + rotated_cols, mask=mask, other=0.0)
        y = q * cos + rotated_q * sin
        tl.store(q_ptr + ordered_cols, y, mask=mask)  # In-place update

    k_ptr += s_id * k_stride_s

    for off_h in range(0, NUM_K_HEADS):
        ordered_cols = off_h * k_stride_h + (ordered_block * k_stride_d)
        rotated_cols = off_h * k_stride_h + (rotated_block * k_stride_d)

        k = tl.load(k_ptr + ordered_cols, mask=mask, other=0.0)
        rotated_k = tl.load(k_ptr + rotated_cols, mask=mask, other=0.0)
        y = k * cos + rotated_k * sin
        tl.store(k_ptr + ordered_cols, y, mask=mask)  # In-place update


def apply_rotary_pos_emb(
    q,
    k,
    cos,
    sin,
    position_ids: Optional[torch.IntTensor] = None,
    rotary_interleaved: bool = False,
    inplace: bool = False,
):
    """
    Apply rotary position embedding to q and k

    Args:
        q: (*, q_heads, head_dim)
        k: (*, k_heads, head_dim)
        cos: (max_seq_len, head_dim // 2)
        sin: (max_seq_len, head_dim // 2)
        position_ids: (*, ), optional, position ids for each token
        rotary_interleaved: whether the head_dim is rotated in an interleaved way

    Returns:
        q_embed: (*, q_heads, head_dim)
        k_embed: (*, k_heads, head_dim)
    """
    logger.debug("GEMS ROTARY_POS_EMBEDDING")
    assert (
        k.shape[-1] == q.shape[-1]
    ), f"q and k must have the same last dimension, got {q.shape} and {k.shape}"
    assert (
        cos.shape[-1] == sin.shape[-1]
    ), f"cos and sin must have the same last dimension, got {cos.shape} and {sin.shape}"
    assert (
        cos.shape[-1] * 2 == q.shape[-1]
    ), f"cos/sin dim must be half of q/k dim, got {cos.shape} and {q.shape}"
    assert cos.stride(-1) == 1, "cos must be contiguous at the last dimension"
    assert sin.stride(-1) == 1, "sin must be contiguous at the last dimension"

    q_shape = q.shape
    k_shape = k.shape

    assert (
        q.shape[:-2] == k.shape[:-2]
    ), f"q and k must have the same length, got {q.shape[:-2]} and {k.shape[:-2]}"
    if position_ids is None:
        assert (
            len(q.shape) == 4
        ), f"q must have 4 dimensions if position_ids is not provided, got {q.shape}"
        seq_len = q.shape[-3]
    else:
        assert (
            position_ids.shape == q.shape[:-2]
        ), f"position_ids must have the same length as q, got {position_ids.shape} and {q.shape[:-2]}"

        position_ids = position_ids.view(-1)
        seq_len = None

    q = q.view(-1, q.shape[-2], q.shape[-1])
    k = k.view(-1, k.shape[-2], k.shape[-1])

    n_tokens, q_heads, head_dim = q.shape
    k_heads = k.shape[-2]

    # Fast 2D head-parallel split-half NeoX path when last dim is contiguous
    if (
        not rotary_interleaved
        and (head_dim & 1) == 0
        and q.stride(2) == 1
        and k.stride(2) == 1
    ):
        half_dim = head_dim // 2
        padded_half_dim = max(triton.next_power_of_2(half_dim), 16)
        even_half = half_dim == padded_half_dim
        num_warps = 2 if padded_half_dim <= 64 else 4
        grid = (n_tokens, q_heads + k_heads)
        p_stride = position_ids.stride(0) if position_ids is not None else 0
        seq_len_arg = seq_len if seq_len is not None else 1

        if inplace:
            with torch_device_fn.device(q.device):
                apply_rotary_pos_emb_neox_2d_inplace_kernel[grid](
                    q,
                    k,
                    cos,
                    sin,
                    position_ids,
                    q.stride(0),
                    q.stride(1),
                    k.stride(0),
                    k.stride(1),
                    p_stride,
                    cos.stride(0),
                    sin.stride(0),
                    seq_len_arg,
                    NUM_Q_HEADS=q_heads,
                    HALF_DIM=half_dim,
                    PADDED_HALF_DIM=padded_half_dim,
                    EVEN_HALF=even_half,
                    num_warps=num_warps,
                )
            return q.view(q_shape), k.view(k_shape)

        q_embed = torch.empty_like(q)
        k_embed = torch.empty_like(k)
        with torch_device_fn.device(q_embed.device):
            apply_rotary_pos_emb_neox_2d_kernel[grid](
                q_embed,
                k_embed,
                q,
                k,
                cos,
                sin,
                position_ids,
                q.stride(0),
                q.stride(1),
                k.stride(0),
                k.stride(1),
                q_embed.stride(0),
                q_embed.stride(1),
                k_embed.stride(0),
                k_embed.stride(1),
                p_stride,
                cos.stride(0),
                sin.stride(0),
                seq_len_arg,
                NUM_Q_HEADS=q_heads,
                HALF_DIM=half_dim,
                PADDED_HALF_DIM=padded_half_dim,
                EVEN_HALF=even_half,
                num_warps=num_warps,
            )
        return q_embed.view(q_shape), k_embed.view(k_shape)

    # Generic fallback (interleaved or strided last dim)
    padded_head_dim = max(triton.next_power_of_2(head_dim), 16)

    if inplace:
        grid = (n_tokens,)
        with torch_device_fn.device(q.device):
            apply_rotary_pos_emb_inplace_kernel[grid](
                q,
                k,
                cos,
                sin,
                position_ids,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                position_ids.stride(0) if position_ids is not None else 0,
                cos.stride(0),
                sin.stride(0),
                seq_len,
                q_heads,
                k_heads,
                head_dim,
                padded_head_dim,
                rotary_interleaved,
                MAX_POSITION_EMBEDDINGS=cos.shape[0],
            )
        return q.view(q_shape), k.view(k_shape)

    q_embed = torch.empty_like(q)
    k_embed = torch.empty_like(k)

    grid = (n_tokens,)
    with torch_device_fn.device(q_embed.device):
        apply_rotary_pos_emb_kernel[grid](
            q_embed,
            k_embed,
            q,
            k,
            cos,
            sin,
            position_ids,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            q_embed.stride(0),
            q_embed.stride(1),
            q_embed.stride(2),
            k_embed.stride(0),
            k_embed.stride(1),
            k_embed.stride(2),
            position_ids.stride(0) if position_ids is not None else 0,
            cos.stride(0),
            sin.stride(0),
            seq_len,
            q_heads,
            k_heads,
            head_dim,
            padded_head_dim,
            rotary_interleaved,
            MAX_POSITION_EMBEDDINGS=cos.shape[0],
        )
    q_embed = q_embed.view(q_shape)
    k_embed = k_embed.view(k_shape)
    return q_embed, k_embed
