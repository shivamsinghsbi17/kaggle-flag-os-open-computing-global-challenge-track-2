# Track 2 MiniCPM5-2B Benchmark Summary

- **Device**: `CPU-only` | **PyTorch**: `2.12.1` | **Triton**: `False`

## Hardware KV Capacity & Int32 Safety Analysis

| Hardware | Model Weights (GiB) | KV Pool (GiB) | Max KV Tokens | 16k Seqs | Exceeds Int32 KV Index |
|---|---:|---:|---:|---:|:---:|
| NVIDIA T4 (16GB) | 4.69 | 7.91 | 197,536 | 11.3 | No |
| NVIDIA P100 (16GB) | 4.69 | 7.91 | 197,536 | 11.3 | No |
| Iluvatar CoreX BI150 (32GB) | 4.69 | 23.11 | 577,020 | 33.1 | YES (needs int64) |
| MetaX C500 (64GB) | 4.69 | 51.91 | 1,296,044 | 74.5 | YES (needs int64) |

## Python Dispatch Fast-Path Microbenchmark (`CachedOp`)

- Source: `real_vllm_fl_dispatch` (`253` custom dispatches / 42-layer step)
- `call_op(...)`: `890.39 ns/call` (`0.2253 ms`/step)
- Upstream `CachedOp`: `229.42 ns/call` (`0.058 ms`/step)
- Patched epoch `CachedOp`: `90.17 ns/call` (`0.0228 ms`/step) — **`2.54x` vs upstream `CachedOp`**, **`9.87x` vs `call_op`**
