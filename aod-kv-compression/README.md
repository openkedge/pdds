# Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression — Reproducibility Artifact

This directory is the immutable public reproducibility package (`aod-kv-compression-v1.3`) for:

> **Jun He and Deying Yu**, *"Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression"* (2026).  
> Builds on prior theoretical foundations in [arXiv:2611.38381v2](https://arxiv.org/abs/2611.38381v2) and [arXiv:2612.10650v1](https://arxiv.org/abs/2612.10650v1).

## What Is Included in `v1.3`

`v1.3` preserves all immutable raw GPU measurements (including the 45 archived baseline JSONs bit-for-bit identical to GPU baseline commit `e5a13ef97ba6af263b636ee04dffb7a292113812`) and adds the complete factorial main-effect/interaction audit, machine-readable prompt-provenance reconciliation ledger (`220` unique prompt IDs, `217` SHA-256 exact source passages, `117` base clusters, and `460/460` secondary-suite overlap), verbatim `THUDM/LongBench` `metrics.py` verification, normalized 32K precision-tier shares, common-reference streaming controls, official external Attention Matching configuration/revision (`adamzweiger/compaction` @ `2020f6d37940fe013e7e7f1ebf409e5d107c5670`), and separated publication figures:

- `pyproject.toml` & `src/cast3/`: Installable Python/PyTorch package:
  - `packed_cache.py`: Physically packed uniform-length KV cache, seal-time projection skip, `CAST3_USE_TRITON=1` dispatch, and native `enable_gqa=True` (`q_len == 1` decode, `0.0` parity).
  - `triton_dequant.py`: Standalone Triton group-32 unpacking kernel (`0.0` bitwise error vs. PyTorch reference, `1.62×–8.51×` isolated microbenchmark speedup, `2.08×–2.73×` end-to-end `dequant_ms` reduction, `1.28×–1.66×` batch-one decode TPOT speedup).
  - `pass3_allocator_and_baselines.py`: Exact discrete MCKP allocation over exact integer physical byte costs, strict-cap per-prompt DP re-budgeting, shared-prefill/profiling fast path, and local competing baselines.
  - `benchmarks_p5.py`: Verbatim `THUDM/LongBench` task-specific scoring (multi-reference SQuAD F1 for QA; Indel `fuzz.ratio` `code_sim_score` for `lcc`/`repobench-p`), official `dataset2maxlen` limits, and disjoint RULER generators.
  - `allocator.py`, `calibrate.py`, `cast_quant.py`, `matched_byte_bench.py`, `oracle_hybrid.py`, `layer_sensitivity.py`, `eval_corpus.py`, `inference_integration.py`, `central_prediction.py`, `memory_atlas.py`, `trace_capture.py`.
- `scripts/`:
  - **Verification, Factorial & Provenance Audits:** `verify_artifact_integrity.py`, `analyze_final_consolidation.py` (complete P1–P7 factorial main effects/interaction, multiplicity families, provenance CSV/JSON ledger, verbatim LongBench check, normalized 32K tiers, common-ref streaming, official AM audit), `verify_presubmission_audit.py`, `verify_pub4_complete.py`, `verify_pub3_protocol_and_math.py`, `verify_theory.py`, `audit_pub1_artifacts.py`, `run_pass3_p0_audit.py`.
  - **Figure & Table Generation:** `generate_presubmission_figure.py` (separated Fig. 4a–b primary factorial quality & Fig. 6a–b Triton systems benchmark), `generate_pub4_figures.py` (all remaining main & appendix figures), `generate_pub2_figures.py`, `publish_aod.py`.
  - **GPU Experiment Drivers:** `run_presubmission_gpu_remediation.sh`, `run_pub1_attribution_2x2.py`, `run_official_attention_matching_eval.py`, `benchmark_triton_dequant.py`, `run_pass3_p5_live_quality.py`, `run_pass3_p6_streaming.py`, `run_pass3_p7_runtime_gate.py`, `run_pass3_p1_p3_p4_offline.py`, `run_pass3_workmachine.sh`, `run_pass2_confound_audit.py`, `run_pub2_attribution.py`.
- `output/`:
  - `output/presubmission/`: Primary strict-cap 600-evaluation ($220$ prompt IDs) $2\times 2$ factorial JSONs with complete untruncated LongBench responses (`unified_2x2_*_n100.json`), fast-path parity log (`attr_2x2_qwen7b_4096_n100.json`), live official external Attention Matching logs (`am_official_*_n20.json`), matched-byte 7B/8B streaming logs (`p6_streaming_matched_*.json`), isolated Triton microbenchmarks (`triton_dequant_llama8b_*.json`), and clean native-GQA Triton runtime gates (`p7_triton_clean_results/`).
  - `output/pass3/`, `output/pass2/`, `output/atlas/`: Immutable archived RTX 3090 CUDA secondary 460-evaluation and trace archives (bit-for-bit identical to baseline commit `e5a13ef97ba6af263b636ee04dffb7a292113812`).
  - `output/verification/`: Machine-readable audit JSONs and provenance tables (`final_consolidation_audit.json`, `prompt_provenance_table.json`, `prompt_provenance_table.csv`, `presubmission_complete_audit.json`, `pub4_complete_audit.json`, `theory_verification.json`, `pub3_protocol_and_math_audit.json`).
- `figures/`: Publication-ready PDF and PNG figures regenerated directly from `output/`.
- `MODEL_AND_DATASET_IDS.json`: Pinned HuggingFace model/dataset revisions, LongBench `data.zip` SHA-256, shared-passage hashes, and exact official external Attention Matching commit/configuration.
- `BASELINE_FIDELITY.md`: Detailed fidelity notes for official external Attention Matching and all local baseline implementations.
- `ARTIFACT_MANIFEST.json`: Full SHA-256 integrity manifest covering every file in the release and cross-checked against baseline commit `e5a13ef97ba6af263b636ee04dffb7a292113812`.
- `requirements.txt`: Python environment dependencies.

## 1. Environment Setup (No GPU Required for Verification, Statistics & Figures)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

## 2. Deterministic Artifact Integrity, Statistical, Mathematical, & Figure Reproduction (CPU-Only)

Run all verification checks from inside `aod-kv-compression/`:

```bash
# 1. Verify SHA-256 digests of every file & immutable raw GPU JSON in ARTIFACT_MANIFEST.json
python -B scripts/verify_artifact_integrity.py

# 2. Run all standalone mathematical, causal-protocol, 47-token secondary, 600-eval primary,
#    complete factorial/provenance consolidation, and packed-cache checks in one command:
python -B scripts/verify_artifact_integrity.py --run-checks

# 3. Optional: pass pinned THUDM/LongBench data.zip to additionally verify content SHA-256 hashes
#    and verbatim THUDM/LongBench metrics.py parity across all 1,500 untruncated generations:
python -B scripts/analyze_final_consolidation.py --longbench-zip /path/to/data.zip --out-dir /tmp/final_audit

# 4. Regenerate all main and appendix figures directly from archived raw JSONs
python -B scripts/generate_pub4_figures.py --out-dir /tmp/repro_figures
python -B scripts/generate_presubmission_figure.py --out-dir /tmp/repro_figures
```

## 3. Full 7B / 8B GPU Reproduction (NVIDIA RTX 3090 24 GiB or Equivalent CUDA GPU)

To reproduce the archived 7B/8B CUDA measurements from scratch (requiring HuggingFace access to `Qwen/Qwen2.5-7B-Instruct` and `meta-llama/Llama-3.1-8B-Instruct` at the pinned revisions in `MODEL_AND_DATASET_IDS.json`, `triton` for Triton runs, and `adamzweiger/compaction` @ `2020f6d37940fe013e7e7f1ebf409e5d107c5670` for official Attention Matching):

```bash
# Primary 600-evaluation strict-cap 2x2 factorial + untruncated official LongBench + official Attention Matching
# + matched-byte 7B/8B streaming + Triton group-32 unpacking (~5.5 hours on RTX 3090)
bash scripts/run_presubmission_gpu_remediation.sh all

# Isolated Triton group-32 unpacking microbenchmark (Llama-3.1-8B geometry)
python -B scripts/benchmark_triton_dequant.py --seq-len 32768 --n-kv-heads 8 --head-dim 128 --n-layers 32 --iters 50 --device cuda --out /tmp/triton_32k.json

# Clean 4-row native-GQA Triton end-to-end runtime gate (CAST3_USE_TRITON=1, ~3-4 minutes on RTX 3090)
CAST3_USE_TRITON=1 python -B scripts/run_pass3_p7_runtime_gate.py \
  --model Qwen/Qwen2.5-7B-Instruct --seq-len 32768 --target-byte-ratio 0.25 \
  --measure-gen-lens 128,512 --out output/presubmission/p7_triton_clean_results/p7_runtime_triton_qwen7b_32768.json

# Secondary 460-evaluation 11-policy baseline suite (~28 GPU-hours on RTX 3090)
bash scripts/run_pass3_workmachine.sh
```

## License

Released under the repository [MIT License](../LICENSE).
