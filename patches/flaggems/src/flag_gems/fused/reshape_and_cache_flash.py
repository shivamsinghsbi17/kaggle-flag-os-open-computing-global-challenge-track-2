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

import torch
import triton
import triton.language as tl

from flag_gems.config import use_c_extension
from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

vendor_name = device.vendor_name


@libentry()
@triton.jit
def reshape_and_cache_flash_kernel(
    key,
    value,
    key_cache,
    value_cache,
    slot_mapping,
    block_stride,
    key_stride,
    value_stride,
    num_heads,
    head_size,
    block_size,
    k_scale,
    v_scale,
    n: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    USE_INT64_OFFSET: tl.constexpr,
):
    token_idx = tl.program_id(0)
    slot_idx = tl.load(slot_mapping + token_idx)
    if slot_idx < 0:
        return

    block_idx = slot_idx // block_size
    block_offset = slot_idx % block_size
    i = tl.arange(0, BLOCK_N)

    # For contiguous [num_blocks, block_size, num_heads, head_size] cache,
    # head_idx * head_size + head_offset == i directly (avoids integer div/mod).
    if USE_INT64_OFFSET:
        tok_i64 = token_idx.to(tl.int64)
        src_key_idx = tok_i64 * key_stride + i
        src_value_idx = tok_i64 * value_stride + i
        tgt_key_value_idx = (
            block_idx.to(tl.int64) * block_stride
            + block_offset.to(tl.int64) * n
            + i
        )
    else:
        src_key_idx = token_idx * key_stride + i
        src_value_idx = token_idx * value_stride + i
        tgt_key_value_idx = block_idx * block_stride + block_offset * n + i

    if EVEN_N:
        tgt_key = tl.load(key + src_key_idx, eviction_policy="evict_first")
        tgt_value = tl.load(value + src_value_idx, eviction_policy="evict_first")
        tl.store(key_cache + tgt_key_value_idx, tgt_key)
        tl.store(value_cache + tgt_key_value_idx, tgt_value)
    else:
        mask = i < n
        tgt_key = tl.load(key + src_key_idx, mask=mask, eviction_policy="evict_first")
        tgt_value = tl.load(
            value + src_value_idx, mask=mask, eviction_policy="evict_first"
        )
        tl.store(key_cache + tgt_key_value_idx, tgt_key, mask=mask)
        tl.store(value_cache + tgt_key_value_idx, tgt_value, mask=mask)


@libentry()
@triton.jit
def reshape_and_cache_flash_packed_kernel(
    key,
    value,
    key_cache,
    value_cache,
    slot_mapping,
    num_tokens,
    block_stride,
    key_stride,
    value_stride,
    block_size,
    n: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    TOKENS_PER_CTA: tl.constexpr,
):
    """Multi-token prefill KV cache store kernel reducing CTA launches by TOKENS_PER_CTA."""
    cta_id = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n

    for t_off in tl.static_range(TOKENS_PER_CTA):
        token_idx = cta_id * TOKENS_PER_CTA + t_off
        if token_idx < num_tokens:
            slot_idx = tl.load(slot_mapping + token_idx)
            if slot_idx >= 0:
                block_idx = slot_idx // block_size
                block_offset = slot_idx % block_size
                src_key_idx = token_idx.to(tl.int64) * key_stride + cols
                src_val_idx = token_idx.to(tl.int64) * value_stride + cols
                tgt_idx = (
                    block_idx.to(tl.int64) * block_stride
                    + block_offset.to(tl.int64) * n
                    + cols
                )
                if EVEN_N:
                    k_vec = tl.load(key + src_key_idx, eviction_policy="evict_first")
                    v_vec = tl.load(value + src_val_idx, eviction_policy="evict_first")
                    tl.store(key_cache + tgt_idx, k_vec)
                    tl.store(value_cache + tgt_idx, v_vec)
                else:
                    k_vec = tl.load(
                        key + src_key_idx, mask=mask, eviction_policy="evict_first"
                    )
                    v_vec = tl.load(
                        value + src_val_idx, mask=mask, eviction_policy="evict_first"
                    )
                    tl.store(key_cache + tgt_idx, k_vec, mask=mask)
                    tl.store(value_cache + tgt_idx, v_vec, mask=mask)


def reshape_and_cache_flash(
    key,  # [num_tokens, num_heads, head_size]
    value,  # [num_tokens, num_heads, head_size]
    key_cache,  # [num_blocks, block_size, num_heads, head_size]
    value_cache,  # [num_blocks, block_size, num_heads, head_size]
    slot_mapping,  # [num_tokens]
    kv_cache_dtype,
    k_scale,
    v_scale,
):
    if use_c_extension:
        logger.debug("GEMS RESHAPE_AND_CACHE_FLASH(C EXTENSION)")
        torch.ops.flag_gems.reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            kv_cache_dtype,
            k_scale,
            v_scale,
        )
        return

    logger.debug("GEMS RESHAPE_AND_CACHE_FLASH")
    if vendor_name == "enflame" and slot_mapping.dtype == torch.int64:
        slot_mapping = slot_mapping.to(torch.int32)
    num_tokens = slot_mapping.size(0)
    if num_tokens == 0:
        return

    num_heads = key.size(1)
    head_size = key.size(2)
    block_size = key_cache.size(1)

    key_stride = key.stride(0)
    value_stride = value.stride(0)
    block_stride = key_cache.stride(0)
    assert key_cache.stride(0) == value_cache.stride(0)

    n = num_heads * head_size
    block_n = triton.next_power_of_2(n)
    even_n = n == block_n
    # Fast contiguous inner layout check: [num_blocks, block_size, num_heads, head_size]
    contiguous_inner = (
        key_cache.stride(-1) == 1
        and key_cache.stride(-2) == head_size
        and key_cache.stride(1) == n
        and value_cache.stride(-1) == 1
        and value_cache.stride(-2) == head_size
        and value_cache.stride(1) == n
        and key.stride(-1) == 1
        and key.stride(-2) == head_size
        and value.stride(-1) == 1
        and value.stride(-2) == head_size
    )

    with torch_device_fn.device(key.device):
        if contiguous_inner and num_tokens >= 256:
            tokens_per_cta = 4
            grid = (triton.cdiv(num_tokens, tokens_per_cta),)
            reshape_and_cache_flash_packed_kernel[grid](
                key,
                value,
                key_cache,
                value_cache,
                slot_mapping,
                num_tokens,
                block_stride,
                key_stride,
                value_stride,
                block_size,
                n=n,
                BLOCK_N=block_n,
                EVEN_N=even_n,
                TOKENS_PER_CTA=tokens_per_cta,
                num_warps=2 if block_n <= 256 else 4,
            )
        else:
            # Ensure even strided inner cache layouts work via standard per-token fallback
            num_warps = 2 if block_n <= 256 else 4
            reshape_and_cache_flash_kernel[(num_tokens,)](
                key,
                value,
                key_cache,
                value_cache,
                slot_mapping,
                block_stride,
                key_stride,
                value_stride,
                num_heads,
                head_size,
                block_size,
                k_scale,
                v_scale,
                n=n,
                BLOCK_N=block_n,
                EVEN_N=even_n,
                USE_INT64_OFFSET=(vendor_name != "enflame"),
                num_warps=num_warps,
            )
