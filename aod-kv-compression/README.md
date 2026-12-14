# Append-Observational Distortion for KV Cache Compression in LLM Inference — Reproducibility Artifact

This directory is the public, immutable reproducibility artifact for:

> **Jun He and Deying Yu**, *"Append-Observational Distortion for KV Cache Compression in LLM Inference"* (2026).  
> Companion to CAST Paper I ([arXiv:2611.38381v2](https://arxiv.org/abs/2611.38381v2)) and CAST Paper II ([arXiv:2612.10650v1](https://arxiv.org/abs/2612.10650v1)).

## Contents

- `src/cast3/`: Complete Python/PyTorch implementation (`PackedCASTQuantCache`, continuation-aware quantization, exact discrete MCKP allocator, calibration solvers, local baseline implementations, and evaluation harnesses).
- `scripts/`:
  - **Verification & Audits:** `verify_artifact_integrity.py`, `verify_theory.py`, `verify_pub3_protocol_and_math.py`, `audit_pub1_artifacts.py`, `audit_pub2_evidence.py`, `verify_pub2_attribution.py`, `run_pass3_p0_audit.py`.
  - **Figure & Table Generation:** `generate_pub2_figures.py`, `publish_aod.py`.
  - **GPU Experiment Drivers:** `run_pass3_p5_live_quality.py`, `run_pass3_p6_streaming.py`, `run_pass3_p7_runtime_gate.py`, `run_pass3_p1_p3_p4_offline.py`, `run_pass3_workmachine.sh`, `run_pass2_confound_audit.py`, `run_pub1_attribution_2x2.py`, `run_pub2_attribution.py`.
- `output/`: Immutable archived raw RTX 3090 CUDA JSON results (bit-for-bit identical to baseline commit `e5a13ef97ba6af263b636ee04dffb7a292113812`) plus machine-readable verification and statistical audit JSONs.
- `figures/`: Publication-ready PDF and PNG figures generated directly from `output/`.
- `MODEL_AND_DATASET_IDS.json`: Exact HuggingFace model/dataset identifiers, pinned commit SHAs, and LongBench `data.zip` SHA-256.
- `BASELINE_FIDELITY.md`: Detailed fidelity notes for all local competing baseline implementations (`KVTuner-style`, `RateQuant-style`, etc.).
- `ARTIFACT_MANIFEST.json`: Full SHA-256 integrity manifest covering all artifact files and cross-checked against baseline commit `e5a13ef97ba6af263b636ee04dffb7a292113812`.
- `requirements.txt`: Exact Python environment dependencies.

## 1. Environment Setup (No GPU Required for Verification, Statistics & Figures)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Deterministic Artifact Integrity, Mathematical, Protocol, & Statistical Verification (CPU-Only)

Run all verification checks from inside `aod-kv-compression/`:

```bash
# 1. Verify SHA-256 digests of every file & immutable raw GPU JSON in ARTIFACT_MANIFEST.json
python -B scripts/verify_artifact_integrity.py

# 2. Verify all mathematical theorems, sharpness constructions, counterexamples, and calibration edge cases
python -B scripts/verify_theory.py --seed 20261207 --out output/verification/theory_verification.json

# 3. Verify P0 primary evaluation timeline (460 active + 100 floor records), causal masks, RoPE parity,
#    common-lift scaling, finite-precision post-projection rounding, and telescoping propagation
python -B scripts/verify_pub3_protocol_and_math.py --out output/verification/pub3_protocol_and_math_audit.json

# 4. Run packed-cache bit-packing, dense-reference parity, streaming seal, and SDPA backend self-test
PYTHONPATH=src python -B -m cast3.packed_cache

# 5. Recompute complete pooled (n=460), cluster-aware (180/179/100 clusters), per-cell, and systems audits
python -B scripts/audit_pub1_artifacts.py

# 6. Regenerate all 4 main figures and 2 appendix figures directly from raw archived JSONs
python -B scripts/generate_pub2_figures.py

# 7. Regenerate LaTeX appendix table fragments from archived JSONs
python -B scripts/publish_aod.py
```

Note: In step 3, the synthetic Qwen2 and Llama causal legality checks run on CPU without downloading weights; the optional pretrained `Qwen/Qwen2.5-0.5B-Instruct` check runs automatically if that snapshot is cached locally and is gracefully skipped otherwise. In step 5, LongBench multi-answer preview rescoring runs automatically if `THUDM/LongBench` `data.zip` (SHA-256 in `MODEL_AND_DATASET_IDS.json`) is cached locally.

## 3. Full 7B / 8B GPU Reproduction (NVIDIA RTX 3090 24 GB or Equivalent CUDA GPU)

To reproduce the archived 7B/8B CUDA measurements from scratch (requiring ~28 GPU-hours and HuggingFace access to `Qwen/Qwen2.5-7B-Instruct` and `meta-llama/Llama-3.1-8B-Instruct` at the pinned revisions in `MODEL_AND_DATASET_IDS.json`):

```bash
# Primary 460-evaluation live inference suite (4K/8K n=100, 32K n=30, 25% physical bytes)
bash scripts/run_pass3_workmachine.sh

# Optional upgraded multi-document re-budgeted 2x2 factorial attribution control (Qwen 32K & Llama 8K)
python -B scripts/run_pub2_attribution.py qwen32k --download
python -B scripts/verify_pub2_attribution.py --run-name qwen32k
python -B scripts/run_pub2_attribution.py llama8k --download
python -B scripts/verify_pub2_attribution.py --run-name llama8k

# Optional matched-byte (25% B) streaming repeated-recompression control
python -B scripts/run_pass3_p6_streaming.py --model Qwen/Qwen2.5-7B-Instruct \
  --n-blocks 8 --tokens-per-block 4096 --include-matched-byte-requant \
  --out output/pass3/p6_streaming_qwen7b_8x4096_matched.json
```

## License

Released under the repository [MIT License](../LICENSE).
