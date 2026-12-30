# [Track 2] Roofline-Driven Kernel Fusion, Split-KV Paged GQA Decode & Zero-Lookup Dispatch for `OpenBMB/MiniCPM5-2B` on FlagOS

**Competition**: [FlagOS Open Computing Global Challenge Season 2 — Track 2](https://www.kaggle.com/competitions/flag-os-open-computing-global-challenge-track-2)  
**Deliverables**: Patched `FlagGems v5.3.5` + `vllm-plugin-FL (flagos-2026-s2)`, runnable [Kaggle GPU Notebook](../notebooks/flagos_track2_minicpm5_solution.ipynb), [Technical Report](../report/TECHNICAL_REPORT.md), and automated submission packager.

---

## Executive Summary

`OpenBMB/MiniCPM5-2B` pairs **42 transformer layers** (`hidden_size=2048`, `intermediate_size=6144`) with aggressive **8:1 Grouped-Query Attention** (`num_attention_heads=16`, `num_key_value_heads=2`, `head_dim=128`). While the `2:16` KV compression limits KV memory to `43,008 B/token` (`42 KiB/tok`), it creates two severe hardware and host bottlenecks in upstream `FlagGems v5.3.5` and `vllm-plugin-FL`:
1. **Severe SM Starvation & Unnecessary Allocations in Decode Attention**: Launching `batch * num_heads_k` CTAs with `Hk=2` under-utilizes 40–104 SM GPUs across `4k`/`16k` context lengths (`68.34%` to `81.47%` of decode HBM traffic is KV cache reads), while `int32` KV indexing overflows `2^31` elements on full BI150 (`23.11 GiB`) and C500 (`51.91 GiB`) KV pools.
2. **Per-Layer Launch, Layout, Debug & Python Dispatch Overhead Across 42 Layers**: `253` custom op calls per step hit upstream `CachedOp`/`call_op` lock/policy/import lookups, `_nvidia/fused/fused_add_rms_norm.py` executes a leftover `print(...)` 42×/step on NVIDIA GPUs, and RoPE/SwiGLU/RMSNorm perform redundant slicing, autograd wrapping, and global memory round-trips.

We resolve these end-to-end with a **6-layer optimization stack** that complies strictly with Track 2 rules (`USE_FLAGGEMS=1`, identical baseline CLI flags, zero quantization/speculative shortcuts).

---

## Key Engineering Contributions (30% Innovation + 70% Performance)

1. **Split-KV Paged GQA Decode Kernel (`flag_gems/ops/{flash_kernel,flash_api,attention}.py`)**
   - Packs all `G=8` query heads per KV head (`Hq=16, Hk=2`) into one `[BLOCK_G=16, BLOCK_K=128]` Tensor Core tile (`8x` fewer K/V HBM reads), splits `seqused_k` cleanly across SMs via `_choose_paged_decode_splits`, handles empty/zero-length splits without `NaN`, and eliminates unused dropout/`unused`/`dummy_cu_seqlens_k` allocations.
2. **`tl.int64` KV Pool Addressing & Multi-Token Prefill Store (`reshape_and_cache_flash.py`, `vllm_fl/platform.py`)**
   - Fixes latent `int32` element overflow when KV pools exceed `4 GiB` (verified necessary on both `32 GB BI150` and `64 GB C500`), coalesces `4` prefill tokens per CTA (`num_warps=2` on decode), and sets default `VLLM_FL_KV_BLOCK_SIZE=32`.
3. **2D Head-Parallel Split-Half NeoX RoPE & Device `cos`/`sin` Caching (`rotary_embedding.py`, `vllm_fl/ops/rotary_embedding.py`)**
   - Replaces upstream serial `512`-element head loops (`%`/`tl.where`/`tl.device_assert`) with a `(n_tokens, q_heads + k_heads)` 2D Triton grid, and caches device-resident `cos`/`sin` in `RotaryEmbeddingFL._get_cos_sin()`.
4. **Packed Direct-Buffer `SiluAndMul` (`silu_and_mul.py`, `vllm_fl/.../activation.py`)**
   - Computes SwiGLU directly on contiguous `[M, 12288]` packed gate+up buffers (`BLOCK_N=512/1024`, `EVEN_D`), bypassing `.chunk(2)`, `@pointwise_dynamic` stride inspection, and autograd on inference.
5. **Persistent Inference Norms & NVIDIA `sm_75` Fixes (`rms_norm.py`, `fused_add_rms_norm.py`, `_nvidia/`)**
   - Removes leftover `print()` inside `_nvidia/fused/fused_add_rms_norm.py`, adds `"7": "turing"` & safe `num_stages: 2` Turing configs, adds `ROWS_PER_CTA=4` weight-pinning prefill kernels, eliminates `inv_rms` allocation & redundant 2D strided `.contiguous()` copies, and matches vLLM FP16/BF16 rounding (`(x * rrms).to(dtype) * w`).
6. **Epoch-Stamped `CachedOp` Zero-Lookup Dispatch (`vllm_fl/dispatch/`)**
   - Replaces repeated per-call manager/policy/IO-dump/lazy-import overhead across `253` ops/step with a single global `_DISPATCH_EPOCH` integer guard (`bump_dispatch_epoch()` on policy/dump changes), preserving exact fallback and strict-mode semantics.

---

## Verified Local Results & Reproducibility

All correctness tests and host Python dispatch A/B benchmarks are verified in this repository (`python3 -m unittest -v tests/test_optimizations.py`, Python `3.12.8`, PyTorch `2.12.1`):

- **Patch & Diff Integrity**: All `25` `.py` files (`ast.parse`) and `turing/tune_configs.yaml` (`yaml.safe_load`) pass; both `patches/flaggems_v5.3.5_track2.patch` (`14` files) and `patches/vllm_plugin_fl_s2_track2.patch` (`12` files) pass `git apply --check` cleanly onto `FlagGems v5.3.5` and `vllm-plugin-FL flagos-2026-s2`.
- **Unit & Differential Math Suite**: **12 / 12 tests PASS**, including Split-KV Paged GQA LSE combine against exact FP32 attention across unaligned lengths & empty splits (`max_abs_err < 1e-5` fp32), strided in-place `FusedAddRMSNorm`, packed `SiluAndMul`, 3D/4D NeoX RoPE, and negative-slot KV scatter.
- **Measured Real `vllm_fl.dispatch` Host Overhead (`results/benchmark_report.json`)**:
  - Upstream `call_op(...)`: **`890.39 ns/call`** (`0.2253 ms` / 42-layer step)
  - Upstream `CachedOp`: **`229.42 ns/call`** (`0.058 ms` / 42-layer step)
  - **Patched Epoch `CachedOp`**: **`90.17 ns/call`** (`0.0228 ms` / 42-layer step) — **`2.54x` speedup vs upstream `CachedOp`**, **`9.87x` speedup vs `call_op`**

---

## Kaggle GPU & Cluster Reproduction Steps

Attach this repository to Kaggle and run [`notebooks/flagos_track2_minicpm5_solution.ipynb`](../notebooks/flagos_track2_minicpm5_solution.ipynb) on **Kaggle T4 GPU** to populate GPU kernel ablation tables, Split-KV decode latency charts (`results/benchmark_charts.png`), and optional `OpenBMB/MiniCPM5-2B` (`--dtype float16` on `sm_75`) throughput/accuracy outputs:

| Target Run | Command / Notebook Cell | Status / Output Artifact |
|---|---|---|
| Local Unit & Differential Suite | `python3 -m unittest -v tests/test_optimizations.py` | **PASSED (12/12)** |
| Local Host Dispatch & Capacity Smoke | `python3 benchmarks/kaggle_t4_benchmark.py --mode smoke` | `results/benchmark_report.json`, `results/summary_tables.md` |
| Kaggle T4 Kernel & Split-KV Ablation | Notebook Cell 5 (`--mode gpu`) | Run on Kaggle T4 -> writes `results/benchmark_charts.png` |
| BI150 / C500 Track 2 Official Benchmark | `./scripts/apply_patches.sh && USE_FLAGGEMS=1 python3 .../benchmark_throughput_serve.py --model /workspace/MiniCPM5-2B --served-model-name minicpm --port 9031 --test-cases '[[4096,1024,64,256],[16384,1024,64,128]]'` | Run on BI150 / MetaX C500 + `MATH-500` L3 |
| FlagOS Portal Zip Export | `python3 scripts/build_submission_zip.py --team-name TeamName` | Outputs `dist/TeamName.zip` (`FlagGems/`, `vllm-plugin-FL/`, `readme.md`, `report.pdf`) |

*(Fill in the Kaggle T4 `results/summary_tables.md` and `MATH-500` rows right after running the attached notebook with GPU enabled before finalizing your Kaggle Writeup submission.)*
