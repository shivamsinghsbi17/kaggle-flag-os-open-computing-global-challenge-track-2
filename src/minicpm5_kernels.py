"""MiniCPM5-2B hardware modeling, PyTorch reference operators, and standalone Triton kernels.

Mirrors the six optimization layers implemented in:
  - patches/flaggems/src/flag_gems/
  - patches/vllm_fl/vllm_fl/

Works cleanly on CPU-only machines (analytical modeling + PyTorch math & split-KV
verification) as well as NVIDIA T4/P100 and BI150/C500 GPUs when Triton + CUDA
are present.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU environments without Triton
    triton = None
    tl = None
    HAS_TRITON = False


# ---------------------------------------------------------------------------
# 1. Exact OpenBMB/MiniCPM5-2B Architecture & Track 2 Benchmark Configs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelArchitecture:
    name: str
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    dtype_bytes: int = 2

    @property
    def gqa_group_size(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def q_proj_out_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_proj_out_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def approx_param_count(self) -> int:
        embed = self.vocab_size * self.hidden_size
        lm_head = 0 if self.tie_word_embeddings else embed
        attn = self.hidden_size * (
            self.q_proj_out_dim
            + 2 * self.kv_proj_out_dim
            + self.q_proj_out_dim
        )
        mlp = 3 * self.hidden_size * self.intermediate_size
        norms = 2 * self.hidden_size
        final_norm = self.hidden_size
        return embed + lm_head + self.num_hidden_layers * (attn + mlp + norms) + final_norm

    @property
    def weights_bytes(self) -> int:
        return self.approx_param_count * self.dtype_bytes

    @property
    def kv_bytes_per_token(self) -> int:
        # 2 tensors (K, V) * layers * kv_heads * head_dim * dtype_bytes
        return (
            2
            * self.num_hidden_layers
            * self.num_key_value_heads
            * self.head_dim
            * self.dtype_bytes
        )

    @property
    def ops_per_step_estimate(self) -> Dict[str, int]:
        # Per transformer layer:
        #   - 2 RMSNorm (first fused with residual from layer >= 1; input_layernorm + post_attention_layernorm)
        #   - 1 RotaryEmbedding (Q + K)
        #   - 1 ReshapeAndCacheFlash (K, V write)
        #   - 1 Paged FlashAttention
        #   - 1 SiLUAndMul (SwiGLU gate+up packed [*, 2*6144])
        return {
            "fused_add_rms_norm": 2 * self.num_hidden_layers - 1,
            "rms_norm": 2,  # layer 0 input_layernorm + final model.norm
            "rotary_embedding": self.num_hidden_layers,
            "reshape_and_cache_flash": self.num_hidden_layers,
            "attention": self.num_hidden_layers,
            "silu_and_mul": self.num_hidden_layers,
            "total_custom_dispatches": 6 * self.num_hidden_layers + 1,
        }


MINICPM5_2B_CONFIG = ModelArchitecture(
    name="openbmb/MiniCPM5-2B",
    hidden_size=2048,
    intermediate_size=6144,
    num_hidden_layers=42,
    num_attention_heads=16,
    num_key_value_heads=2,
    head_dim=128,
    vocab_size=130560,
    max_position_embeddings=131072,
    rms_norm_eps=1e-6,
    rope_theta=5000000.0,
    tie_word_embeddings=False,
    dtype_bytes=2,
)


@dataclass(frozen=True)
class GPUProfile:
    name: str
    vram_gb: float
    mem_bw_gbs: float
    fp16_tflops: float
    num_sms: int
    gpu_memory_utilization: float = 0.90


HARDWARE_PROFILES: Dict[str, GPUProfile] = {
    "kaggle_t4": GPUProfile("NVIDIA T4 (16GB)", 16.0, 320.0, 65.0, 40, 0.85),
    "kaggle_p100": GPUProfile("NVIDIA P100 (16GB)", 16.0, 732.0, 21.2, 56, 0.85),
    "iluvatar_bi150": GPUProfile("Iluvatar CoreX BI150 (32GB)", 32.0, 1200.0, 128.0, 64, 0.90),
    "metax_c500": GPUProfile("MetaX C500 (64GB)", 64.0, 1600.0, 150.0, 104, 0.90),
}


TRACK2_WORKLOADS = (
    {"name": "4k_ctx", "input_len": 4096, "output_len": 1024, "num_prompts": 64, "max_concurrency": 256},
    {"name": "16k_ctx", "input_len": 16384, "output_len": 1024, "num_prompts": 64, "max_concurrency": 128},
)


def estimate_kv_capacity(
    gpu: GPUProfile,
    model: ModelArchitecture = MINICPM5_2B_CONFIG,
    activation_reserve_gb: float = 1.0,
    block_size: int = 32,
) -> Dict[str, float]:
    """Estimate KV cache pool capacity, max concurrent tokens, and int32 overflow risk."""
    usable_bytes = gpu.vram_gb * (1024**3) * gpu.gpu_memory_utilization
    kv_budget_bytes = max(0.0, usable_bytes - model.weights_bytes - activation_reserve_gb * (1024**3))
    max_tokens = int(kv_budget_bytes // model.kv_bytes_per_token)
    max_blocks = max_tokens // block_size
    # K or V tensor element count across [num_blocks, block_size, num_kv_heads, head_dim]
    elements_per_k_or_v = (kv_budget_bytes / 2.0) / model.dtype_bytes
    exceeds_int32_elements = elements_per_k_or_v >= float(2**31)
    return {
        "gpu": gpu.name,
        "weights_gb": model.weights_bytes / (1024**3),
        "kv_budget_gb": kv_budget_bytes / (1024**3),
        "kv_bytes_per_token": model.kv_bytes_per_token,
        "max_kv_tokens": max_tokens,
        "max_kv_blocks": max_blocks,
        "block_size": block_size,
        "max_concurrent_4k_seqs": max_tokens / 5120.0,
        "max_concurrent_16k_seqs": max_tokens / 17408.0,
        "exceeds_int32_kv_elements": exceeds_int32_elements,
    }


def estimate_decode_step_memory_traffic(
    batch_size: int,
    kv_len: int,
    model: ModelArchitecture = MINICPM5_2B_CONFIG,
) -> Dict[str, float]:
    """Analytical HBM traffic (MiB) for one decode step: GEMM weights vs KV reads vs elementwise ops."""
    weights_mib = model.weights_bytes / (1024**2)
    kv_read_bytes = batch_size * kv_len * model.kv_bytes_per_token
    kv_read_mib = kv_read_bytes / (1024**2)
    # Hidden-state activations moved by RMSNorm / RoPE / SiLU*Mul (~7 full passes/layer uncompressed)
    elem_bytes = (
        batch_size
        * model.num_hidden_layers
        * (2 * 3 * model.hidden_size + 3 * model.intermediate_size + 2 * (model.q_proj_out_dim + model.kv_proj_out_dim))
        * model.dtype_bytes
    )
    elem_mib = elem_bytes / (1024**2)
    return {
        "batch_size": batch_size,
        "kv_len": kv_len,
        "weights_read_mib": weights_mib,
        "kv_read_mib": kv_read_mib,
        "elementwise_rw_mib": elem_mib,
        "total_rw_mib": weights_mib + kv_read_mib + elem_mib,
        "kv_fraction": kv_read_mib / max(1e-9, weights_mib + kv_read_mib + elem_mib),
    }


# ---------------------------------------------------------------------------
# 2. Pure-PyTorch Mathematical & Algorithmic Reference Operators
# ---------------------------------------------------------------------------


def ref_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Reference vLLM-style RMSNorm matching FlagGems cast order."""
    x_fp32 = x.to(torch.float32)
    var = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    rrms = torch.rsqrt(var + eps)
    return (x_fp32 * rrms).to(x.dtype) * weight


def ref_fused_add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """In-place semantics match vLLM/FlagGems: modifies x and residual and returns (x, residual)."""
    updated_res = (x.to(torch.float32) + residual.to(torch.float32)).to(residual.dtype)
    residual.copy_(updated_res)
    normed = ref_rms_norm(updated_res, weight, eps=eps)
    x.copy_(normed)
    return x, residual


def ref_silu_and_mul_packed(x: torch.Tensor) -> torch.Tensor:
    """Reference SwiGLU computed from packed [..., 2*d] input."""
    d = x.shape[-1] // 2
    gate = x[..., :d].to(torch.float32)
    up = x[..., d:].to(torch.float32)
    return ((gate * torch.sigmoid(gate)) * up).to(x.dtype)


def ref_rotary_neox_2d(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: Optional[torch.Tensor] = None,
    inplace: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference split-half NeoX rotary embedding matching apply_rotary_pos_emb_neox_2d."""
    q_in = q if inplace else q.clone()
    k_in = k if inplace else k.clone()

    orig_q_ndim = q_in.ndim
    if orig_q_ndim == 3:
        n_tokens = q_in.shape[0]
        pos = torch.arange(n_tokens, device=q.device) % cos.shape[0] if position_ids is None else position_ids.long().reshape(-1)
        c = cos[pos].unsqueeze(1).to(torch.float32)  # [n_tokens, 1, half_dim]
        s = sin[pos].unsqueeze(1).to(torch.float32)
        q_work, k_work = q_in, k_in
    else:
        # [B, T, H, D]
        n_tokens = q_in.shape[1]
        pos = (
            torch.arange(n_tokens, device=q.device) % cos.shape[0]
            if position_ids is None
            else position_ids.long()
        )
        c = cos[pos]
        if c.ndim == 2:
            c = c.unsqueeze(0).unsqueeze(2)
            s = sin[pos].unsqueeze(0).unsqueeze(2)
        else:
            c = c.unsqueeze(2)
            s = sin[pos].unsqueeze(2)
        c = c.to(torch.float32)
        s = s.to(torch.float32)
        q_work, k_work = q_in, k_in

    half_dim = q_work.shape[-1] // 2
    for tensor in (q_work, k_work):
        x0 = tensor[..., :half_dim].to(torch.float32)
        x1 = tensor[..., half_dim:].to(torch.float32)
        y0 = (x0 * c - x1 * s).to(tensor.dtype)
        y1 = (x1 * c + x0 * s).to(tensor.dtype)
        tensor[..., :half_dim] = y0
        tensor[..., half_dim:] = y1

    return q_in, k_in


def ref_reshape_and_cache_flash(
    key: torch.Tensor,  # [num_tokens, num_heads_k, head_dim]
    value: torch.Tensor,  # [num_tokens, num_heads_k, head_dim]
    key_cache: torch.Tensor,  # [num_blocks, block_size, num_heads_k, head_dim]
    value_cache: torch.Tensor,  # [num_blocks, block_size, num_heads_k, head_dim]
    slot_mapping: torch.Tensor,  # [num_tokens]
) -> None:
    """Reference paged KV scatter skipping negative padded slots."""
    block_size = key_cache.shape[1]
    slots = slot_mapping.to(torch.int64)
    valid_mask = slots >= 0
    if not bool(valid_mask.any()):
        return
    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    valid_slots = slots[valid_idx]
    block_idx = torch.div(valid_slots, block_size, rounding_mode="floor")
    block_off = valid_slots % block_size
    key_cache[block_idx, block_off] = key[valid_idx].to(key_cache.dtype)
    value_cache[block_idx, block_off] = value[valid_idx].to(value_cache.dtype)


def ref_paged_gqa_attention(
    q: torch.Tensor,  # [batch, num_heads, head_dim]
    key_cache: torch.Tensor,  # [num_blocks, block_size, num_heads_k, head_dim]
    value_cache: torch.Tensor,  # [num_blocks, block_size, num_heads_k, head_dim]
    seqused_k: torch.Tensor,  # [batch]
    page_table: torch.Tensor,  # [batch, max_num_pages]
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
):
    """Exact fp32 reference for paged GQA single-token decode attention."""
    batch_size, num_heads, head_dim = q.shape
    num_heads_k = key_cache.shape[2]
    block_size = key_cache.shape[1]
    groups = num_heads // num_heads_k
    if softmax_scale is None:
        softmax_scale = head_dim**-0.5

    out = torch.zeros_like(q)
    lse = torch.full((num_heads, batch_size), float("-inf"), dtype=torch.float32, device=q.device)

    for b in range(batch_size):
        k_len = int(seqused_k[b].item())
        if k_len <= 0:
            continue
        indices = torch.arange(k_len, device=q.device, dtype=torch.int64)
        logical_pages = torch.div(indices, block_size, rounding_mode="floor")
        page_offsets = indices % block_size
        phys_pages = page_table[b, logical_pages].to(torch.int64)
        k_seq = key_cache[phys_pages, page_offsets].to(torch.float32)  # [k_len, Hk, D]
        v_seq = value_cache[phys_pages, page_offsets].to(torch.float32)

        for hk in range(num_heads_k):
            k_h = k_seq[:, hk, :]  # [k_len, D]
            v_h = v_seq[:, hk, :]  # [k_len, D]
            q_h = q[b, hk * groups : (hk + 1) * groups, :].to(torch.float32)  # [G, D]
            logits = (q_h @ k_h.t()) * softmax_scale  # [G, k_len]
            m = logits.max(dim=-1, keepdim=True).values
            exp_l = torch.exp(logits - m)
            z = exp_l.sum(dim=-1, keepdim=True)
            probs = exp_l / z
            out_h = probs @ v_h  # [G, D]
            out[b, hk * groups : (hk + 1) * groups] = out_h.to(out.dtype)
            lse[hk * groups : (hk + 1) * groups, b] = (m.squeeze(-1) + torch.log(z.squeeze(-1)))

    return (out, lse) if return_lse else out


def ref_paged_gqa_decode_splitkv(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    seqused_k: torch.Tensor,
    page_table: torch.Tensor,
    n_splits: int = 4,
    block_n: int = 64,
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
):
    """Exact algorithmic PyTorch mirror of flash_paged_gqa_decode_splitkv + combine kernels."""
    batch_size, num_heads, head_dim = q.shape
    num_heads_k = key_cache.shape[2]
    block_size = key_cache.shape[1]
    groups = num_heads // num_heads_k
    if softmax_scale is None:
        softmax_scale = head_dim**-0.5

    out_splits = torch.zeros(
        (batch_size, num_heads, n_splits, head_dim), dtype=torch.float32, device=q.device
    )
    lse_splits = torch.full(
        (batch_size, num_heads, n_splits), float("-inf"), dtype=torch.float32, device=q.device
    )

    for b in range(batch_size):
        k_len = int(seqused_k[b].item())
        total_n_blocks = (k_len + block_n - 1) // block_n if k_len > 0 else 0
        blocks_per_split = (total_n_blocks + n_splits - 1) // n_splits if total_n_blocks > 0 else 0
        for s in range(n_splits):
            start_blk = s * blocks_per_split
            end_blk = min(start_blk + blocks_per_split, total_n_blocks)
            if start_blk >= end_blk:
                continue
            start_tok = start_blk * block_n
            end_tok = min(end_blk * block_n, k_len)
            idx = torch.arange(start_tok, end_tok, device=q.device, dtype=torch.int64)
            lp = torch.div(idx, block_size, rounding_mode="floor")
            po = idx % block_size
            pp = page_table[b, lp].to(torch.int64)
            k_seg = key_cache[pp, po].to(torch.float32)  # [len_s, Hk, D]
            v_seg = value_cache[pp, po].to(torch.float32)
            for hk in range(num_heads_k):
                q_h = q[b, hk * groups : (hk + 1) * groups].to(torch.float32)
                logits = (q_h @ k_seg[:, hk, :].t()) * softmax_scale
                m = logits.max(dim=-1, keepdim=True).values
                exp_l = torch.exp(logits - m)
                z = exp_l.sum(dim=-1, keepdim=True)
                out_splits[b, hk * groups : (hk + 1) * groups, s] = (exp_l / z) @ v_seg[:, hk, :]
                lse_splits[b, hk * groups : (hk + 1) * groups, s] = (
                    m.squeeze(-1) + torch.log(z.squeeze(-1))
                )

    # Combine splits numerically identically to flash_paged_gqa_decode_combine_kernel
    max_lse = lse_splits.max(dim=-1, keepdim=True).values
    safe_max = torch.where(max_lse == float("-inf"), torch.zeros_like(max_lse), max_lse)
    valid_s = lse_splits != float("-inf")
    w_s = torch.where(valid_s, torch.exp(lse_splits - safe_max), torch.zeros_like(lse_splits))
    z_sum = w_s.sum(dim=-1, keepdim=True)
    weights = torch.where(z_sum > 0.0, w_s / torch.clamp(z_sum, min=1e-38), torch.zeros_like(w_s))
    out = (weights.unsqueeze(-1) * out_splits).sum(dim=2).to(q.dtype)

    if return_lse:
        final_lse = torch.where(
            z_sum.squeeze(-1) > 0.0,
            safe_max.squeeze(-1) + torch.log(torch.clamp(z_sum.squeeze(-1), min=1e-38)),
            torch.full((batch_size, num_heads), float("-inf"), dtype=torch.float32, device=q.device),
        ).transpose(0, 1).contiguous()
        return out, final_lse
    return out


def choose_paged_decode_splits(
    batch_size: int, num_heads_k: int, max_seqlen_k: int, num_sms: int, num_splits: int = 0
) -> int:
    """Mirror of flag_gems.ops.flash_api._choose_paged_decode_splits."""
    if num_splits > 0:
        return min(num_splits, 8, max(1, (max_seqlen_k + 63) // 64))
    if max_seqlen_k < 256 or batch_size == 0:
        return 1
    base_ctas = batch_size * num_heads_k
    if base_ctas >= 2 * num_sms and max_seqlen_k < 2048:
        return 1
    target_ctas = max(2 * num_sms, base_ctas)
    desired = (target_ctas + max(1, base_ctas) - 1) // max(1, base_ctas)
    max_by_len = max(1, max_seqlen_k // 128)
    return max(1, min(8, desired, max_by_len))


# ---------------------------------------------------------------------------
# 3. Standalone Optimized Triton Kernels (for T4/P100/GPU Ablation Benchmarks)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit(do_not_specialize=["eps"])
    def _triton_fused_add_rms_norm_kernel(
        input_ptr,
        residual_ptr,
        w_ptr,
        in_stride_r,
        r_stride_r,
        M,
        N,
        eps,
        BLOCK_SIZE: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        cdtype = (
            tl.float32
            if (
                tl.constexpr(input_ptr.dtype.element_ty == tl.float16)
                or tl.constexpr(input_ptr.dtype.element_ty == tl.bfloat16)
            )
            else input_ptr.dtype.element_ty
        )
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N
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
                y = (x * rrms).to(input_ptr.dtype.element_ty) * w
                tl.store(in_row, y, mask=mask)

    @triton.jit(do_not_specialize=["eps"])
    def _triton_rms_norm_infer_kernel(
        out_ptr,
        in_ptr,
        w_ptr,
        M,
        N,
        eps,
        BLOCK_SIZE: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        cdtype = (
            tl.float32
            if (
                tl.constexpr(in_ptr.dtype.element_ty == tl.float16)
                or tl.constexpr(in_ptr.dtype.element_ty == tl.bfloat16)
            )
            else in_ptr.dtype.element_ty
        )
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)
        base_row = pid * ROWS_PER_CTA
        for r_off in tl.static_range(ROWS_PER_CTA):
            row = base_row + r_off
            if row < M:
                off = row.to(tl.int64) * N + cols
                x = tl.load(in_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(cdtype)
                var = tl.sum(x * x, axis=0) / N
                rrms = tl.math.rsqrt(var + eps)
                y = (x * rrms).to(in_ptr.dtype.element_ty) * w
                tl.store(out_ptr + off, y, mask=mask)

    @triton.jit
    def _triton_silu_and_mul_packed_kernel(
        x_ptr,
        out_ptr,
        d,
        BLOCK_N: tl.constexpr,
        EVEN_D: tl.constexpr,
    ):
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
            gate = tl.load(in_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            up = tl.load(in_row + d + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            res = (gate * tl.sigmoid(gate)) * up
            tl.store(out_row + cols, res.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _triton_rotary_neox_2d_inplace_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        pos_ptr,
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
                tl.store(q_base + cols, (x0 * cos - x1 * sin).to(q_ptr.dtype.element_ty))
                tl.store(q_base + HALF_DIM + cols, (x1 * cos + x0 * sin).to(q_ptr.dtype.element_ty))
            else:
                mask = cols < HALF_DIM
                x0 = tl.load(q_base + cols, mask=mask, other=0.0).to(tl.float32)
                x1 = tl.load(q_base + HALF_DIM + cols, mask=mask, other=0.0).to(tl.float32)
                tl.store(q_base + cols, (x0 * cos - x1 * sin).to(q_ptr.dtype.element_ty), mask=mask)
                tl.store(q_base + HALF_DIM + cols, (x1 * cos + x0 * sin).to(q_ptr.dtype.element_ty), mask=mask)
        else:
            k_h = (h_id - NUM_Q_HEADS).to(tl.int64)
            k_base = k_ptr + s_id * k_stride_s + k_h * k_stride_h
            if EVEN_HALF:
                x0 = tl.load(k_base + cols).to(tl.float32)
                x1 = tl.load(k_base + HALF_DIM + cols).to(tl.float32)
                tl.store(k_base + cols, (x0 * cos - x1 * sin).to(k_ptr.dtype.element_ty))
                tl.store(k_base + HALF_DIM + cols, (x1 * cos + x0 * sin).to(k_ptr.dtype.element_ty))
            else:
                mask = cols < HALF_DIM
                x0 = tl.load(k_base + cols, mask=mask, other=0.0).to(tl.float32)
                x1 = tl.load(k_base + HALF_DIM + cols, mask=mask, other=0.0).to(tl.float32)
                tl.store(k_base + cols, (x0 * cos - x1 * sin).to(k_ptr.dtype.element_ty), mask=mask)
                tl.store(k_base + HALF_DIM + cols, (x1 * cos + x0 * sin).to(k_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _triton_reshape_and_cache_flash_packed_kernel(
        key_ptr,
        value_ptr,
        key_cache_ptr,
        value_cache_ptr,
        slot_mapping_ptr,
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
        cta_id = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < n
        for t_off in tl.static_range(TOKENS_PER_CTA):
            token_idx = cta_id * TOKENS_PER_CTA + t_off
            if token_idx < num_tokens:
                slot_idx = tl.load(slot_mapping_ptr + token_idx)
                if slot_idx >= 0:
                    block_idx = slot_idx // block_size
                    block_offset = slot_idx % block_size
                    src_k = token_idx.to(tl.int64) * key_stride + cols
                    src_v = token_idx.to(tl.int64) * value_stride + cols
                    tgt = (
                        block_idx.to(tl.int64) * block_stride
                        + block_offset.to(tl.int64) * n
                        + cols
                    )
                    if EVEN_N:
                        kv = tl.load(key_ptr + src_k, eviction_policy="evict_first")
                        vv = tl.load(value_ptr + src_v, eviction_policy="evict_first")
                        tl.store(key_cache_ptr + tgt, kv)
                        tl.store(value_cache_ptr + tgt, vv)
                    else:
                        kv = tl.load(key_ptr + src_k, mask=mask, eviction_policy="evict_first")
                        vv = tl.load(value_ptr + src_v, mask=mask, eviction_policy="evict_first")
                        tl.store(key_cache_ptr + tgt, kv, mask=mask)
                        tl.store(value_cache_ptr + tgt, vv, mask=mask)

    @triton.jit(do_not_specialize=["batch_size", "max_seqlen_k", "n_splits"])
    def _triton_paged_gqa_decode_splitkv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        out_splits_ptr,
        lse_splits_ptr,
        seqused_k_ptr,
        page_table_ptr,
        q_row_stride,
        q_head_stride,
        k_page_stride,
        k_row_stride,
        k_head_stride,
        v_page_stride,
        v_row_stride,
        v_head_stride,
        page_table_batch_stride,
        batch_size,
        max_seqlen_k,
        n_splits,
        scale_softmax: tl.constexpr,
        scale_softmax_log2: tl.constexpr,
        num_heads: tl.constexpr,
        num_heads_k: tl.constexpr,
        G: tl.constexpr,
        head_dim: tl.constexpr,
        page_block_size: tl.constexpr,
        BLOCK_G: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        bid = tl.program_id(0)
        hk_id = tl.program_id(1)
        split_id = tl.program_id(2)

        k_len = tl.load(seqused_k_ptr + bid).to(tl.int32)
        total_n_blocks = tl.cdiv(k_len, BLOCK_N)
        blocks_per_split = tl.cdiv(total_n_blocks, n_splits)
        start_block = split_id * blocks_per_split
        end_block = tl.minimum(start_block + blocks_per_split, total_n_blocks)

        g_offs = tl.arange(0, BLOCK_G)
        d_offs = tl.arange(0, BLOCK_K)
        g_mask = g_offs < G
        d_mask = d_offs < head_dim
        q_head_offs = hk_id * G + g_offs

        split_lse_ptrs = (
            lse_splits_ptr
            + (bid.to(tl.int64) * num_heads + q_head_offs.to(tl.int64)) * n_splits
            + split_id
        )
        split_out_ptrs = (
            out_splits_ptr
            + ((bid.to(tl.int64) * num_heads + q_head_offs[:, None].to(tl.int64)) * n_splits + split_id)
            * head_dim
            + d_offs[None, :]
        )

        if start_block >= end_block:
            tl.store(split_lse_ptrs, float("-inf"), mask=g_mask)
            tl.store(
                split_out_ptrs,
                tl.zeros((BLOCK_G, BLOCK_K), dtype=tl.float32),
                mask=g_mask[:, None] & d_mask[None, :],
            )
            return

        q_ptrs = (
            q_ptr
            + bid.to(tl.int64) * q_row_stride
            + q_head_offs[:, None].to(tl.int64) * q_head_stride
            + d_offs[None, :]
        )
        Q = tl.load(q_ptrs, mask=g_mask[:, None] & d_mask[None, :], other=0.0)

        k_base = k_ptr + hk_id.to(tl.int64) * k_head_stride
        v_base = v_ptr + hk_id.to(tl.int64) * v_head_stride
        pt_row = page_table_ptr + bid.to(tl.int64) * page_table_batch_stride

        acc_ = tl.zeros((BLOCK_G, BLOCK_K), dtype=tl.float32)
        rowmax_ = tl.full((BLOCK_G,), float("-inf"), dtype=tl.float32)
        rowsum_ = tl.zeros((BLOCK_G,), dtype=tl.float32)
        n_offs = tl.arange(0, BLOCK_N)

        for n_block in range(start_block, end_block):
            kv_idx = n_block * BLOCK_N + n_offs
            kv_mask = kv_idx < k_len
            logical_page = kv_idx // page_block_size
            page_off = kv_idx % page_block_size
            phys_page = tl.load(pt_row + logical_page, mask=kv_mask, other=0).to(tl.int64)

            k_off = phys_page * k_page_stride + page_off.to(tl.int64) * k_row_stride
            v_off = phys_page * v_page_stride + page_off.to(tl.int64) * v_row_stride

            K = tl.load(
                k_base + k_off[None, :] + d_offs[:, None],
                mask=kv_mask[None, :] & d_mask[:, None],
                other=0.0,
            )
            V = tl.load(
                v_base + v_off[:, None] + d_offs[None, :],
                mask=kv_mask[:, None] & d_mask[None, :],
                other=0.0,
            )

            S = tl.dot(Q, K, out_dtype=tl.float32)
            S = tl.where(kv_mask[None, :], S, float("-inf"))

            m_ij = tl.max(S, axis=1)
            m_new = tl.maximum(rowmax_, m_ij)
            m_new_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            p_scale = tl.where(
                rowmax_ == float("-inf"),
                0.0,
                tl.math.exp2((rowmax_ - m_new_safe) * scale_softmax_log2),
            )
            P = tl.math.exp2(S * scale_softmax_log2 - m_new_safe[:, None] * scale_softmax_log2)
            rowsum_ = rowsum_ * p_scale + tl.sum(P, axis=1)
            acc_ = acc_ * p_scale[:, None] + tl.dot(
                P.to(v_ptr.dtype.element_ty), V, out_dtype=tl.float32
            )
            rowmax_ = m_new

        valid_row = (rowsum_ > 0.0) & (rowmax_ != float("-inf"))
        inv_sum = tl.where(valid_row, 1.0 / rowsum_, 0.0)
        out_norm = acc_ * inv_sum[:, None]
        lse = tl.where(valid_row, rowmax_ * scale_softmax + tl.log(rowsum_), float("-inf"))
        tl.store(split_lse_ptrs, lse, mask=g_mask)
        tl.store(split_out_ptrs, out_norm, mask=g_mask[:, None] & d_mask[None, :])

    @triton.jit(do_not_specialize=["n_splits"])
    def _triton_paged_gqa_decode_combine_kernel(
        out_ptr,
        lse_ptr,
        out_splits_ptr,
        lse_splits_ptr,
        o_row_stride,
        o_head_stride,
        batch_size,
        n_splits,
        WRITE_LSE: tl.constexpr,
        num_heads: tl.constexpr,
        head_dim: tl.constexpr,
        BLOCK_K: tl.constexpr,
        MAX_N_SPLITS: tl.constexpr,
    ):
        bid = tl.program_id(0)
        hid = tl.program_id(1)
        s_offs = tl.arange(0, MAX_N_SPLITS)
        s_mask = s_offs < n_splits
        d_offs = tl.arange(0, BLOCK_K)
        d_mask = d_offs < head_dim

        lse_base = lse_splits_ptr + (bid.to(tl.int64) * num_heads + hid) * n_splits
        lse_s = tl.load(lse_base + s_offs, mask=s_mask, other=float("-inf"))
        max_lse = tl.max(lse_s, axis=0)
        safe_max = tl.where(max_lse == float("-inf"), 0.0, max_lse)

        valid_s = s_mask & (lse_s != float("-inf"))
        w_s = tl.where(valid_s, tl.exp(lse_s - safe_max), 0.0)
        z_sum = tl.sum(w_s, axis=0)
        weights = tl.where(z_sum > 0.0, w_s / z_sum, 0.0)

        out_base = out_splits_ptr + (bid.to(tl.int64) * num_heads + hid) * n_splits * head_dim
        out_splits = tl.load(
            out_base + s_offs[:, None] * head_dim + d_offs[None, :],
            mask=valid_s[:, None] & d_mask[None, :],
            other=0.0,
        )
        out_vec = tl.sum(weights[:, None] * out_splits, axis=0).to(out_ptr.dtype.element_ty)
        o_ptrs = out_ptr + bid.to(tl.int64) * o_row_stride + hid.to(tl.int64) * o_head_stride + d_offs
        tl.store(o_ptrs, out_vec, mask=d_mask)

        if WRITE_LSE:
            final_lse = tl.where(z_sum > 0.0, safe_max + tl.log(z_sum), float("-inf"))
            tl.store(lse_ptr + hid.to(tl.int64) * batch_size + bid, final_lse)


def _require_triton() -> None:
    if not HAS_TRITON:
        raise RuntimeError("Triton is required to launch standalone GPU kernels")


def triton_fused_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor]:
    _require_triton()
    N = x.shape[-1]
    M = x.numel() // N
    x_2d = x.reshape(M, N)
    r_2d = residual.reshape(M, N)
    block_size = triton.next_power_of_2(N)
    rows_per_cta = 4 if M > 256 else 1
    num_warps = 8 if N >= 2048 else 4
    grid = (triton.cdiv(M, rows_per_cta),)
    _triton_fused_add_rms_norm_kernel[grid](
        x_2d,
        r_2d,
        weight,
        x_2d.stride(0),
        r_2d.stride(0),
        M,
        N,
        eps,
        BLOCK_SIZE=block_size,
        ROWS_PER_CTA=rows_per_cta,
        num_warps=num_warps,
    )
    return x, residual


def triton_rms_norm_infer(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    _require_triton()
    N = x.shape[-1]
    M = x.numel() // N
    out = torch.empty_like(x)
    block_size = triton.next_power_of_2(N)
    rows_per_cta = 4 if M > 256 else 1
    num_warps = 8 if N >= 2048 else 4
    grid = (triton.cdiv(M, rows_per_cta),)
    _triton_rms_norm_infer_kernel[grid](
        out,
        x.contiguous(),
        weight,
        M,
        N,
        eps,
        BLOCK_SIZE=block_size,
        ROWS_PER_CTA=rows_per_cta,
        num_warps=num_warps,
    )
    return out


def triton_silu_and_mul_packed(x: torch.Tensor) -> torch.Tensor:
    _require_triton()
    d = x.shape[-1] // 2
    x_c = x.contiguous()
    M = x_c.numel() // (2 * d)
    out = torch.empty((*x.shape[:-1], d), dtype=x.dtype, device=x.device)
    block_n = 512 if M <= 128 else 1024
    even_d = (d % block_n) == 0
    grid = (M, triton.cdiv(d, block_n))
    _triton_silu_and_mul_packed_kernel[grid](
        x_c,
        out,
        d,
        BLOCK_N=block_n,
        EVEN_D=even_d,
        num_warps=4 if block_n <= 512 else 8,
    )
    return out


def triton_rotary_neox_2d(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    _require_triton()
    n_tokens, num_q_heads, head_dim = q.shape
    num_k_heads = k.shape[1]
    half_dim = head_dim // 2
    padded_half = triton.next_power_of_2(half_dim)
    even_half = half_dim == padded_half
    p_stride = 0 if position_ids is None else position_ids.stride(0)
    _triton_rotary_neox_2d_inplace_kernel[(n_tokens, num_q_heads + num_k_heads)](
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
        n_tokens,
        NUM_Q_HEADS=num_q_heads,
        HALF_DIM=half_dim,
        PADDED_HALF_DIM=padded_half,
        EVEN_HALF=even_half,
        num_warps=2 if padded_half <= 64 else 4,
    )
    return q, k


def triton_reshape_and_cache_flash(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    _require_triton()
    num_tokens = slot_mapping.size(0)
    if num_tokens == 0:
        return
    num_heads = key.size(1)
    head_size = key.size(2)
    block_size = key_cache.size(1)
    n = num_heads * head_size
    block_n = triton.next_power_of_2(n)
    even_n = n == block_n
    tokens_per_cta = 4 if num_tokens >= 256 else 1
    num_warps = 2 if n <= 256 else 4
    grid = (triton.cdiv(num_tokens, tokens_per_cta),)
    _triton_reshape_and_cache_flash_packed_kernel[grid](
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        num_tokens,
        key_cache.stride(0),
        key.stride(0),
        value.stride(0),
        block_size,
        n=n,
        BLOCK_N=block_n,
        EVEN_N=even_n,
        TOKENS_PER_CTA=tokens_per_cta,
        num_warps=num_warps,
    )


def triton_paged_gqa_decode_splitkv(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    seqused_k: torch.Tensor,
    page_table: torch.Tensor,
    softmax_scale: Optional[float] = None,
    n_splits: int = 0,
    return_softmax_lse: bool = False,
):
    _require_triton()
    batch_size, num_heads, head_dim = q.shape
    num_heads_k = key_cache.shape[2]
    page_block_size = key_cache.shape[1]
    q_groups = num_heads // num_heads_k
    max_seqlen_k = int(seqused_k.max().item()) if batch_size > 0 else 0
    if softmax_scale is None:
        softmax_scale = head_dim**-0.5

    if n_splits <= 0:
        num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        n_splits = choose_paged_decode_splits(batch_size, num_heads_k, max_seqlen_k, num_sms, 0)
        n_splits = max(2, n_splits)

    block_g = max(16, triton.next_power_of_2(q_groups))
    block_k = max(16, triton.next_power_of_2(head_dim))
    block_n = 64
    max_n_splits = max(2, triton.next_power_of_2(n_splits))
    M_LOG2E = 1.4426950408889634074
    scale_log2 = softmax_scale * M_LOG2E

    out = torch.empty_like(q, dtype=value_cache.dtype)
    out_splits = torch.empty(
        (batch_size, num_heads, n_splits, head_dim), dtype=torch.float32, device=q.device
    )
    lse_splits = torch.empty(
        (batch_size, num_heads, n_splits), dtype=torch.float32, device=q.device
    )
    lse = (
        torch.empty((num_heads, batch_size), dtype=torch.float32, device=q.device)
        if return_softmax_lse
        else out
    )

    _triton_paged_gqa_decode_splitkv_kernel[(batch_size, num_heads_k, n_splits)](
        q,
        key_cache,
        value_cache,
        out_splits,
        lse_splits,
        seqused_k,
        page_table,
        q.stride(0),
        q.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        page_table.stride(0),
        batch_size,
        max_seqlen_k,
        n_splits,
        scale_softmax=softmax_scale,
        scale_softmax_log2=scale_log2,
        num_heads=num_heads,
        num_heads_k=num_heads_k,
        G=q_groups,
        head_dim=head_dim,
        page_block_size=page_block_size,
        BLOCK_G=block_g,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=2 if page_block_size >= 16 else 1,
    )

    _triton_paged_gqa_decode_combine_kernel[(batch_size, num_heads)](
        out,
        lse,
        out_splits,
        lse_splits,
        out.stride(0),
        out.stride(1),
        batch_size,
        n_splits,
        WRITE_LSE=return_softmax_lse,
        num_heads=num_heads,
        head_dim=head_dim,
        BLOCK_K=block_k,
        MAX_N_SPLITS=max_n_splits,
        num_warps=4,
    )
    return (out, lse) if return_softmax_lse else out


__all__ = [
    "HAS_TRITON",
    "ModelArchitecture",
    "MINICPM5_2B_CONFIG",
    "GPUProfile",
    "HARDWARE_PROFILES",
    "TRACK2_WORKLOADS",
    "estimate_kv_capacity",
    "estimate_decode_step_memory_traffic",
    "ref_rms_norm",
    "ref_fused_add_rms_norm",
    "ref_silu_and_mul_packed",
    "ref_rotary_neox_2d",
    "ref_reshape_and_cache_flash",
    "ref_paged_gqa_attention",
    "ref_paged_gqa_decode_splitkv",
    "choose_paged_decode_splits",
    "triton_fused_add_rms_norm",
    "triton_rms_norm_infer",
    "triton_silu_and_mul_packed",
    "triton_rotary_neox_2d",
    "triton_reshape_and_cache_flash",
    "triton_paged_gqa_decode_splitkv",
]
