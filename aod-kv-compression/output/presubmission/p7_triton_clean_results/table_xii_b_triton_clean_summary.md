# Clean 4-Row Triton Runtime Gate Results (Zero Full-KV TPOT Drift)

Re-run on a cool, idle RTX 3090 (`CAST3_USE_TRITON=1`, 100% `flash_attention`) after fixing the GQA `repeat_interleave` overhead in `src/cast3/packed_cache.py` (`enable_gqa=True` on CUDA, eliminating 448–512 MiB/layer memory copies during decode).

## 1. Full-KV Baseline Parity Check (Table V vs. Clean Triton Session)

| Config | Table V Full-KV TPOT (ms) | Clean Triton Session Full-KV TPOT (ms) | Delta | Full-KV tok/s | SDPA Backend |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Qwen7B 4K | 22.45 | 22.68 | +1.1% | 44.1 | `flash_attention` |
| Qwen7B 32K | 30.02 | 29.68 | -1.1% | 33.7 | `flash_attention` |
| Llama8B 4K | 25.54 | 25.42 | -0.5% | 39.3 | `flash_attention` |
| Llama8B 32K | 41.80 | 41.52 | -0.7% | 24.1 | `flash_attention` |

## 2. Updated Table XII(B) — End-to-End Triton Group-32 Dequantization Runtime

| Config | Full-KV TPOT (tok/s) | PyTorch OnAOD TPOT / Deq. (ms) | Triton OnAOD TPOT / Deq. (ms) | Triton OffAOD TPOT / Deq. (ms) | Triton K4V2 TPOT / Deq. (ms) | Same-Sess. B1 (On / Off) | Same-Sess. G=512 (On / Off) | PyTorch→Triton Speedup (TPOT / Deq.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen7B 4K | 22.68 ms (44.1) | 38.34 / 25.5 | 29.86 / 10.91 | 29.84 / 11.11 | 28.96 / 9.44 | 0.76x / 0.76x | 0.70x / 0.77x | 1.28x / 2.34x |
| Qwen7B 32K | 29.68 ms (33.7) | 103.54 / 60.6 | 68.05 / 22.19 | 69.06 / 23.31 | 67.54 / 19.98 | 0.44x / 0.43x | 0.69x / 0.74x | 1.52x / 2.73x |
| Llama8B 4K | 25.42 ms (39.3) | 70.31 / 56.4 | 42.24 / 23.72 | 42.20 / 23.58 | 40.00 / 19.89 | 0.60x / 0.60x | 0.55x / 0.62x | 1.66x / 2.38x |
| Llama8B 32K | 41.52 ms (24.1) | 209.53 / 155.3 | 129.14 / 74.78 | 129.40 / 74.86 | 127.77 / 73.23 | 0.32x / 0.32x | 0.52x / 0.57x | 1.62x / 2.08x |

### Key Summary Notes for Table XII(B) Footnote
- **Full-KV TPOT parity**: Within **-1.1% to +1.0%** of Table V across all 4 cells (`22.68`, `29.68`, `25.42`, `41.52 ms` vs. Table V `22.45`, `30.02`, `25.54`, `41.80 ms`), completely eliminating the prior session drift.
- **End-to-end TPOT speedup (PyTorch -> Triton OnAOD)**: **1.28x–1.66x** (`38.3->29.9`, `103.5->68.1`, `70.3->42.2`, `209.5->129.1 ms`).
- **End-to-end dequant_ms speedup (PyTorch -> Triton OnAOD)**: **2.08x–2.73x** (`25.5->10.9`, `60.6->22.2`, `56.4->23.7`, `155.3->74.8 ms`).
- **Uniform K4V2 same-session B1 ratios with Triton**: 0.78x, 0.44x, 0.64x, 0.32x.

## 3. Ready-to-Paste LaTeX Rows for Table XII(B)

```latex
Qwen7B 4K & 22.68\,ms (44.1) & 25.5 & 29.86/10.91 & 29.84/11.11 & 9.44 & 0.76$\times$/0.76$\times$ & 0.70$\times$/0.77$\times$ \\
Qwen7B 32K & 29.68\,ms (33.7) & 60.6 & 68.05/22.19 & 69.06/23.31 & 19.98 & 0.44$\times$/0.43$\times$ & 0.69$\times$/0.74$\times$ \\
Llama8B 4K & 25.42\,ms (39.3) & 56.4 & 42.24/23.72 & 42.20/23.58 & 19.89 & 0.60$\times$/0.60$\times$ & 0.55$\times$/0.62$\times$ \\
Llama8B 32K & 41.52\,ms (24.1) & 155.3 & 129.14/74.78 & 129.40/74.86 & 73.23 & 0.32$\times$/0.32$\times$ & 0.52$\times$/0.57$\times$ \\
```

## 4. Source JSON Artifacts
- `output/presubmission/p7_runtime_triton_qwen7b_4096.json`
- `output/presubmission/p7_runtime_triton_qwen7b_32768.json`
- `output/presubmission/p7_runtime_triton_llama8b_4096.json`
- `output/presubmission/p7_runtime_triton_llama8b_32768.json`

