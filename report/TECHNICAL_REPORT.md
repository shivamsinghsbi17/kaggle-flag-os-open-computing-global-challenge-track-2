# Technical Report: High-Throughput Inference Optimization of `OpenBMB/MiniCPM5-2B` on FlagOS (`vllm-plugin-FL` + `FlagGems`)

**Competition**: FlagOS Open Computing Global Challenge Season 2 — Track 2  
**Target Model**: `OpenBMB/MiniCPM5-2B` (`LlamaForCausalLM`, 42 layers, GQA `16:2`, `D=128`, `H=2048`, `I=6144`)  
**Modified Upstreams**: `flagos-ai/FlagGems` (`v5.3.5`) & `flagos-ai/vllm-plugin-FL` (`flagos-2026-s2`)

---

## 1. Workload Characterization & Bottleneck Profiling

From `/tmp/upstream/minicpm5_config.json` and `src/minicpm5_kernels.py`, `OpenBMB/MiniCPM5-2B` exhibits a **deep, narrow, strongly grouped-query** profile that behaves very differently from shallower 7B/8B models:

| Parameter | Value | Systems Consequence |
|---|---:|---|
| `num_hidden_layers` | `42` | `253` custom op dispatches per decode step (`42×6 + 1`), inflating Python host dispatch overhead and small-kernel launch gaps |
| `hidden_size` | `2048` | Entire norm row fits cleanly in `BLOCK_SIZE=2048` SRAM/registers with `num_warps=8`, enabling persistent multi-row prefill kernels |
| `intermediate_size` | `6144` | Packed gate+up MLP tensor has shape `[M, 12288]`; naive `chunk(2)` + dynamic pointwise Triton forces strided loads and extra indexing |
| `num_attention_heads` / `num_key_value_heads` | `16` / `2` (`G=8`) | Only **2 KV heads** per layer! Standard `[batch, num_heads_k]` decode launches just `2 * batch` CTAs (massive SM under-utilization on 40–104 SM GPUs) |
| `head_dim` | `128` | Half rotary dim = `64`; coalesced split-half vector loads fit in one `64`-lane chunk |
| `tie_word_embeddings` | `false` (`vocab=130560`) | ~`2.518B` parameters (~`4.69 GiB` FP16/BF16 weights); **KV cache = `43,008` bytes/token** (`42 KiB/tok`) |

### 1.1 Hardware KV Capacity & 32-Bit Addressing Hazard

Evaluating KV pool capacity with `estimate_kv_capacity()` (`dtype_bytes=2`, `1.0 GiB` activation headroom) reveals a critical correctness hazard on Track 2 target hardware:

| Hardware | Usable Util | Weights (GiB) | KV Pool (GiB) | Max KV Tokens | Concurrent 16k Seqs (`16384+1024`) | Exceeds `int32` Elements (`>= 2^31`) |
|---|---:|---:|---:|---:|---:|:---:|
| NVIDIA T4 (16 GB) | 0.85 | 4.69 | 7.91 | 197,536 | 11.3 | No |
| NVIDIA P100 (16 GB) | 0.85 | 4.69 | 7.91 | 197,536 | 11.3 | No |
| Iluvatar CoreX BI150 (32 GB) | 0.90 | 4.69 | 23.11 | 577,020 | 33.1 | **YES (`tl.int64` required)** |
| MetaX C500 (64 GB) | 0.90 | 4.69 | 51.91 | 1,296,044 | 74.5 | **YES (`tl.int64` required)** |

On BI150 (32 GB) and C500 (64 GB), either `key_cache` or `value_cache` alone exceeds `4 GiB` (`2^31` FP16/BF16 elements). Any Triton pointer arithmetic using `int32` block offsets (`block_idx * block_stride`) silently wraps to negative offsets and corrupts long-context attention outputs.

### 1.2 Decode Memory-Traffic Dominance

For batched Track 2 decode steps (`estimate_decode_step_memory_traffic()`):
- **`B=64, KV=4096`**: `4800.33 MiB` weights vs **`10752.00 MiB` KV reads** (**68.34%** of total `15733.46 MiB` HBM traffic).
- **`B=32, KV=16384`**: `4800.33 MiB` weights vs **`21504.00 MiB` KV reads** (**81.47%** of total `26394.89 MiB` HBM traffic).

Throughput and TTFT/TPOT are therefore governed by **Paged GQA KV bandwidth utilization**, **SM occupancy at `Hk=2`**, **prefill/decode memory-bound elementwise overhead**, and **Python/C++ dispatch overhead across 42 layers**.

---

## 2. Architecture of the Six-Layer Optimization Stack

### Layer 1 — Split-KV Paged GQA Decode Kernel (`flag_gems/ops/{flash_kernel,flash_api,attention}.py`)
- **Upstream Bottleneck**: `mha_varlan_fwd` allocates unconditional scratch tensors (`p`, `philox_args`, `unused`), requires `cu_seqlens_k` even for paged decode (`flash_attn_varlen_opt_func` allocates `dummy_cu_seqlens_k`), and under-occupies SMs when `batch * num_heads_k` is small (`Hk=2` on MiniCPM5-2B) or leaves `num_splits > 0` rejected (`RuntimeError` in `attention.py`).
- **Implementation**:
  - `flash_paged_gqa_decode_splitkv_kernel`: grid `(batch_size, num_heads_k, n_splits)`. Each CTA loads all `G = 8` query heads sharing KV head `hk_id` into a single `[BLOCK_G=16, BLOCK_K=128]` Tensor Core tile (eliminating `8x` redundant K/V HBM reads vs non-GQA-packed attention) and walks `BLOCK_N=64` paged blocks using explicit `tl.int64` offsets.
  - Empty splits (`start_block >= end_block` or `k_len == 0`) write `lse = -inf` and `out = 0.0` explicitly instead of emitting `NaN`.
  - `flash_paged_gqa_decode_combine_kernel` performs a numerically stabilized LogSumExp reduction across splits (`valid_s = s_mask & (lse_s != float("-inf"))`), preserving exact zeros and `-inf` LSE when all splits are empty.
  - `_choose_paged_decode_splits(...)` chooses `n_splits` up to `8` to target `>= 2 * num_sms` CTAs while skipping combine overhead when `max_seqlen_k < 256` or SM occupancy is already saturated.
  - Eliminated unused `philox_args`, `p`, and `unused` tensor allocations on inference (`p_dropout == 0` / `not return_softmax`), plus removed unconditional `dummy_cu_seqlens_k` allocation.

### Layer 2 — Int64-Safe Multi-Token `ReshapeAndCacheFlash` & KV Block Alignment (`flag_gems/fused/reshape_and_cache_flash.py`, `vllm_fl/platform.py`)
- **Upstream Bottleneck**: Single-token-per-CTA launch launches `N_tokens` tiny CTAs (`n = 2 * 128 = 256` elements = 512 bytes) during 4k/16k prefill, defaults `block_size` to `16` on several paths, and performs 32-bit stride arithmetic (`block_idx * block_stride`).
- **Implementation**:
  - `reshape_and_cache_flash_packed_kernel`: processes `TOKENS_PER_CTA=4` for `num_tokens >= 256` (cutting prefill CTA count 4x), uses `num_warps=2` on decode (`n <= 256`), and promotes block/token offsets to `tl.int64` whenever `vendor_name != "enflame"`.
  - Added `VLLM_FL_KV_BLOCK_SIZE` defaulting to `32` in `vllm_fl/platform.py` when `cache_config.block_size is None` on CUDA/Iluvatar/MetaX for improved paged KV page coalescing.

### Layer 3 — 2D Head-Parallel Split-Half NeoX RoPE & Device `cos`/`sin` Cache (`flag_gems/fused/rotary_embedding.py`, `vllm_fl/ops/rotary_embedding.py`)
- **Upstream Bottleneck**: Upstream `apply_rotary_pos_emb_kernel` executes a serial `for off_h` loop over heads inside each token CTA (`head_dim <= 512`), performs integer `%`, `tl.where`, and `tl.device_assert` inside the hot kernel, and `RotaryEmbeddingFL.forward_oot` invokes `.to(device)` + `.chunk(2, dim=-1)` on `cos_sin_cache` 42 times per step.
- **Implementation**:
  - `apply_rotary_pos_emb_neox_2d_inplace_kernel` and `apply_rotary_pos_emb_neox_2d_kernel` parallelize over a 2D grid `(n_tokens, q_heads + k_heads)`, cutting per-thread live registers and branching cleanly for NeoX split-half tensors (`half_dim = 64`).
  - Added `_cached_cos` / `_cached_sin` pointer-validated cache in `RotaryEmbeddingFL._get_cos_sin()` eliminating 42 redundant view/device checks per forward pass.

### Layer 4 — Packed Coalesced `SiluAndMul` Inference Kernel (`flag_gems/fused/silu_and_mul.py`, `modules/activation.py`, `vllm_fl/.../activation.py`)
- **Upstream Bottleneck**: Slicing `[..., :d]` and `[..., d:]`, dispatching through `@pointwise_dynamic` runtime stride codegen + `SiluAndMul.apply` autograd wrapper, and computing `tl.fdiv` instead of `gate * tl.sigmoid(gate)`.
- **Implementation**:
  - `silu_and_mul_packed_kernel` operates directly on contiguous `[..., 2*d]` buffers with 2D tiling (`BLOCK_N=512` for decode `M <= 128`, `1024` for prefill) and `EVEN_D` mask elimination (`6144 % 1024 == 0`), routed cleanly via `gems_silu_and_mul_packed` in `vllm-plugin-FL` when contiguous and inference-only (`not torch.is_grad_enabled()`), plus bypassing `SiluAndMul.apply` when gradients are disabled.

### Layer 5 — Persistent Inference RMSNorm / `FusedAddRMSNorm` & NVIDIA Backend Fixes (`flag_gems/ops/rms_norm.py`, `fused/fused_add_rms_norm.py`, `modules/normalization.py`, `_nvidia/`)
- **Upstream Bottleneck**:
  1. Leftover `print("\n .......test for mutibackend specific fused op fused_add_rms_norm ........\n")` inside `_nvidia/fused/fused_add_rms_norm.py` executing on stdout **42+ times per forward step** on NVIDIA GPUs!
  2. Missing `"7": "turing"` mapping in `_nvidia/__init__.py` and missing Turing `sm_75` (`64 KB` shared memory) configs for `mm` & `attention`.
  3. Non-contiguous 2D row-strided `fused_add_rms_norm` fell back to `.contiguous()` + `copy_()` temporary copies, allocated `inv_rms` / autograd state on inference, and ran `1` row/CTA for large prefill batches (`M > 256`).
- **Implementation**:
  - Removed the leftover `print()` and delegated `_nvidia/fused/fused_add_rms_norm.py` cleanly.
  - Added Turing `sm_75` mapping and safe `num_stages: 2` configs (without unsupported `SPLIT_K` in `mm_kernel_general`).
  - Added `rms_norm_forward_inference` (no autograd, no `inv_rms` write) and persistent `ROWS_PER_CTA=4` kernels (`rms_norm_infer_persistent_kernel`, `fused_add_rms_norm_persistent_kernel`) pinning `weight` in registers across 4 rows on prefill (`M > 256`), using `tl.math.rsqrt` and preserving in-place 2D strided writes directly (`stride(-1) == 1`).

### Layer 6 — Epoch-Stamped `CachedOp` Zero-Lookup Dispatch (`vllm_fl/dispatch/`)
- **Upstream Bottleneck**: Every `CachedOp.__call__` acquired manager state, validated `policy_epoch` and `io_dumper`, and backend wrappers ran `from flag_gems.modules... import ...` per call (`253` times/step across 42 layers).
- **Implementation**:
  - Introduced global `_DISPATCH_EPOCH` (`bump_dispatch_epoch()`) wired into `policy.py`, `manager.py`, and `io_dumper.py`.
  - Flattened `CachedOp.__call__` to a single integer check (`self._dispatch_epoch == _types_mod._DISPATCH_EPOCH and _OP_FAST_PATH_ENABLED and not _io_dumper._enabled`) invoking `_fn(*args, **kwargs)` directly while retaining exact fallback (`strict` / `_mark_failed_impl`) and IO-dump semantics.
  - Moved `flag_gems` imports to module scope in `vllm_fl/dispatch/backends/flaggems/impl/{normalization,activation,rotary}.py` and eliminated `@functools.wraps` `is_available` lambdas via `OpImpl.available_fn`.

---

## 3. Verification Results (Observed Locally)

### 3.1 Automated Unit & Differential Test Suite (`tests/test_optimizations.py`)
Executed via `python3 -m unittest -v tests/test_optimizations.py` on Python `3.12.8`, PyTorch `2.12.1`:
- **12 / 12 tests PASSED in `3.022s`**:
  - AST parse on all **25** patched `.py` files and YAML parse on `turing/tune_configs.yaml`.
  - `git apply --check` PASS on both `patches/flaggems_v5.3.5_track2.patch` (`64,471 B`, 14 files) and `patches/vllm_plugin_fl_s2_track2.patch` (`26,768 B`, 12 files) against clean checkouts of upstream `FlagGems v5.3.5` and `vllm-plugin-FL flagos-2026-s2`.
  - Numerical equivalence checks across `RMSNorm` + non-contiguous strided `FusedAddRMSNorm`, packed `SiluAndMul`, NeoX split-half 3D/4D `RotaryEmbedding`, negative-slot `ReshapeAndCacheFlash`, and Split-KV Paged GQA (`Hq=16, Hk=2, D=128`) including empty splits (`k_len=0, 1, 17, 63, 64, 65, 193, 777`; `max_abs_err < 1e-5` fp32).
  - Subprocess behavioral verification of real `vllm_fl.dispatch.CachedOp`: `_resolve_impl` called **1 time** across 501 hot calls; `with_preference("reference")`, `enable_io_dump`/`disable_io_dump`, non-strict fallback, and `with_strict_mode()` all verified.

### 3.2 Real `vllm_fl.dispatch` Host Latency A/B (`results/benchmark_report.json`)
Measured directly comparing real patched `patches/vllm_fl/vllm_fl/dispatch` against upstream `/tmp/upstream/vllm-plugin-FL/vllm_fl/dispatch` (`25,000` iterations, `253` ops / 42-layer decode step):

| Dispatch Path | Per-Call Latency (ns) | 42-Layer Step CPU Time (ms) | Speedup vs Patched |
|---|---:|---:|---:|
| Upstream `call_op(...)` | 890.39 | 0.2253 | `9.87x` slower |
| Upstream `CachedOp` | 229.42 | 0.0580 | `2.54x` slower |
| **Patched Epoch `CachedOp`** | **90.17** | **0.0228** | **Baseline (1.00x)** |

---

## 4. Target GPU & Serving Benchmark Templates (Run on Kaggle T4 / BI150 / C500)

Local macOS host lacks CUDA/Triton GPUs; all GPU kernel microbenchmarks and end-to-end serving numbers must be measured directly on GPU via `notebooks/flagos_track2_minicpm5_solution.ipynb` or `benchmarks/kaggle_t4_benchmark.py --mode gpu`.

| Workload / Metric | Hardware | Baseline (`v5.3.5` + `s2`) | Optimized (Ours) | Delta |
|---|---|---:|---:|---:|
| Triton Kernel Suite (`benchmark_cuda_operators`, fp16) | Kaggle T4 (16 GB) | `[Run notebook Cell 5]` | `[Run notebook Cell 5]` | `[Auto-generated in results/summary_tables.md]` |
| Serving `4096, 1024, 64, 256` (`Total tok/s` / `TTFT ms`) | BI150 / C500 (`USE_FLAGGEMS=1`) | `[Cluster baseline]` | `[Run scripts/apply_patches.sh]` | `[Pending cluster run]` |
| Serving `16384, 1024, 64, 128` (`Total tok/s` / `TTFT ms`) | BI150 / C500 (`USE_FLAGGEMS=1`) | `[Cluster baseline]` | `[Run scripts/apply_patches.sh]` | `[Pending cluster run]` |
| `evalscope` `MATH-500` Level 3 (`>= 0.95` gate) | BI150 / C500 / T4 (`fp16`) | `0.962` (competition ref) | `[Verify on target GPU]` | `[Preserves fp16/bf16 parity]` |
