# Compressing Without Guessing the Future: Continuation-Fidelity KV Cache Compression for LLM Inference — Reproducibility Artifact

This directory is the public reproducibility package (`aod-kv-compression-v1.2`) for:

> **Jun He and Deying Yu**, *"Compressing Without Guessing the Future: Continuation-Fidelity KV Cache Compression for LLM Inference"* (2026).  
> Builds on prior foundations in [arXiv:2611.38381v2](https://arxiv.org/abs/2611.38381v2) and [arXiv:2612.10650v1](https://arxiv.org/abs/2612.10650v1).

## What Is Included in `v1.2`

`v1.2` retains all immutable raw GPU measurements from `v1.1` (45 JSONs bit-for-bit identical to GPU baseline commit `e5a13ef97ba6af263b636ee04dffb7a292113812`) and adds the complete RTX 3090 primary $600$-prompt strict-cap $2\times 2$ factorial, untruncated official `fuzz.ratio` LongBench evaluation, official external Attention Matching (`adamzweiger/compaction`) benchmark, matched-byte 7B/8B streaming controls, and fused Triton group-32 unpacking kernel with native GQA decode:

- `pyproject.toml` & `src/cast3/`: Installable Python/PyTorch package:
  - `packed_cache.py`: Physically packed uniform-length KV cache (`PackedCASTQuantCache`), seal-time projection skip, `CAST3_USE_TRITON=1` dispatch, and native `enable_gqa=True` (`q_len == 1` decode, `0.0` parity).
  - `triton_dequant.py`: Fused Triton group-32 unpacking kernel (`0.0` bitwise error vs. PyTorch reference, `1.62×–8.51×` isolated kernel speedup, `2.08×–2.73×` end-to-end `dequant_ms` reduction).
  - `pass3_allocator_and_baselines.py`: Exact discrete MCKP allocation over exact integer physical byte costs, strict-cap per-prompt DP re-budgeting, shared-prefill/profiling fast path, and local competing baselines.
  - `benchmarks_p5.py`: Exact Indel `fuzz_ratio`, official per-task LongBench generation limits, 32K LongBench subsets, and disjoint RULER generators.
  - `allocator.py`, `calibrate.py`, `cast_quant.py`, `matched_byte_bench.py`, `oracle_hybrid.py`, `layer_sensitivity.py`, `eval_corpus.py`, `inference_integration.py`, `central_prediction.py`, `memory_atlas.py`, `trace_capture.py`.
- `scripts/`:
  - **Verification & Audits:** `verify_artifact_integrity.py`, `verify_presubmission_audit.py`, `verify_pub4_complete.py`, `verify_pub3_protocol_and_math.py`, `verify_theory.py`, `audit_pub1_artifacts.py`, `run_pass3_p0_audit.py`.
  - **Figure & Table Generation:** `generate_presubmission_figure.py` (primary $2\times 2$ factorial & Triton figure), `generate_pub4_figures.py` (all remaining main & appendix figures), `generate_pub2_figures.py`, `publish_aod.py`.
  - **GPU Experiment Drivers:** `run_presubmission_gpu_remediation.sh` (consolidated 4-workflow CUDA driver), `run_pub1_attribution_2x2.py`, `run_official_attention_matching_eval.py`, `benchmark_triton_dequant.py`, `run_pass3_p5_live_quality.py`, `run_pass3_p6_streaming.py`, `run_pass3_p7_runtime_gate.py`, `run_pass3_p1_p3_p4_offline.py`, `run_pass3_workmachine.sh`, `run_pass2_confound_audit.py`, `run_pub2_attribution.py`.
- `output/`:
  - `output/presubmission/`: Primary strict-cap 600-prompt ($220$-cluster) $2\times 2$ factorial JSONs (`unified_2x2_*_n100.json`), fast-path parity log (`attr_2x2_qwen7b_4096_n100.json`), live official external Attention Matching logs (`am_official_*_n20.json`), matched-byte 7B/8B streaming logs (`p6_streaming_matched_*.json`), isolated Triton microbenchmarks (`triton_dequant_llama8b_*.json`), and clean native-GQA Triton runtime gates (`p7_triton_clean_results/`).
  - `output/pass3/`, `output/pass2/`, `output/atlas/`: Immutable archived RTX 3090 CUDA baseline JSONs (bit-for-bit identical to GPU baseline commit `e5a13ef97ba6af263b636ee04dffb7a292113812`).
  - `output/verification/`: Machine-readable verification and 47-token statistical audit JSONs (`presubmission_complete_audit.json`, `pub4_complete_audit.json`, `theory_verification.json`, `pub3_protocol_and_math_audit.json`).
- `figures/`: Publication-ready PDF and PNG figures generated directly from `output/`.
- `MODEL_AND_DATASET_IDS.json`: Pinned HuggingFace model/dataset identifiers, commit SHAs, and LongBench `data.zip` SHA-256.
- `BASELINE_FIDELITY.md`: Detailed fidelity notes for both official external Attention Matching and all local baseline implementations.
- `ARTIFACT_MANIFEST.json`: Full SHA-256 integrity manifest covering every file in the release and cross-checked against baseline commit `e5a13ef97ba6af263b636ee04dffb7a292113812`.
- `requirements.txt`: Exact Python environment dependencies.

## 1. Environment Setup & Package Installation (No GPU Required for Verification, Statistics & Figures)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

## 2. Deterministic Artifact Integrity, Mathematical, Protocol, 47-Token Statistical, & Figure Verification (CPU-Only)

Run all verification checks from inside `aod-kv-compression/`:

```bash
# 1. Verify SHA-256 digests of every file & immutable raw GPU JSON in ARTIFACT_MANIFEST.json
python -B scripts/verify_artifact_integrity.py

# 2. Verify all mathematical theorems, sharpness constructions, counterexamples, and calibration edge cases
python -B scripts/verify_theory.py --seed 20261207 --out /tmp/theory_verification.json

# 3. Verify causal protocol timeline (560/560 records), causal masks, RoPE parity, common-lift scaling,
#    finite-precision rounding, and hybrid-state telescoping propagation
python -B scripts/verify_pub3_protocol_and_math.py --out /tmp/pub3_protocol_audit.json

# 4. Recompute all 47-token secondary multi-baseline statistics, 180/179/100-cluster CIs, Higham IEEE-754
#    projection bounds, calibration edge cases, and binary MiB/GiB systems tables
python -B scripts/verify_pub4_complete.py --out /tmp/pub4_complete_audit.json

# 5. Recompute the primary 600-prompt (220-cluster) strict-cap 2x2 factorial, untruncated fuzz.ratio LongBench,
#    official external Attention Matching (n=80), matched-byte streaming, clean native-GQA Triton P7 parity,
#    and all forensic cross-suite / Qwen 32K RULER diagnostics
python -B scripts/verify_presubmission_audit.py --out /tmp/presubmission_complete_audit.json

# 6. Run packed-cache bit-packing, dense-reference parity, streaming seal, and SDPA backend self-test
python -B -m cast3.packed_cache

# 7. Regenerate all main and appendix figures directly from archived raw JSONs
python -B scripts/generate_presubmission_figure.py
python -B scripts/generate_pub4_figures.py
```

Or run steps 1–6 in one command via:

```bash
python -B scripts/verify_artifact_integrity.py --run-checks
```

Note: In step 3, synthetic Qwen2 and Llama causal legality checks run on CPU without downloading weights; the optional pretrained `Qwen/Qwen2.5-0.5B-Instruct` check runs automatically if cached locally and is gracefully skipped otherwise.

## 3. Full 7B / 8B GPU Reproduction (NVIDIA RTX 3090 24 GiB or Equivalent CUDA GPU)

To reproduce the archived 7B/8B CUDA measurements from scratch (requiring HuggingFace access to `Qwen/Qwen2.5-7B-Instruct` and `meta-llama/Llama-3.1-8B-Instruct` at the pinned revisions in `MODEL_AND_DATASET_IDS.json`, plus `triton` for Triton kernel runs and `adamzweiger/compaction` for the official external Attention Matching benchmark):

```bash
# Primary 600-prompt strict-cap 2x2 factorial + untruncated fuzz.ratio LongBench + official Attention Matching
# + matched-byte 7B/8B streaming + Triton group-32 unpacking (~5.5 hours on RTX 3090)
bash scripts/run_presubmission_gpu_remediation.sh

# Clean 4-row native-GQA Triton end-to-end runtime gate (CAST3_USE_TRITON=1, ~3-4 minutes on RTX 3090)
CAST3_USE_TRITON=1 python -B scripts/run_pass3_p7_runtime_gate.py \
  --model Qwen/Qwen2.5-7B-Instruct --seq-len 32768 --target-byte-ratio 0.25 \
  --measure-gen-lens 128,512 --out output/presubmission/p7_triton_clean_results/p7_runtime_triton_qwen7b_32768.json

# Secondary 460-evaluation 11-policy baseline suite (~28 GPU-hours on RTX 3090)
bash scripts/run_pass3_workmachine.sh
```

## License

Released under the repository [MIT License](../LICENSE).
