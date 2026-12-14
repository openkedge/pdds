#!/usr/bin/env bash
# Turnkey Pass 3 GPU Work-Machine Playbook (CAST Paper III)
# Executes P0 Audit, P1 10-way Protection, P3 Isolated Allocator & Horizon Sweep,
# P4 Contemporary Baselines, P5 100-Prompt Full-Model Quality Gate, P6 Streaming
# Block-Sealing Lifecycle, and P7 Runtime / Capacity Gate on CUDA (Qwen2.5-7B & Llama-3.1-8B).
#
# Usage:
#   bash scripts/run_pass3_workmachine.sh self_tests
#   bash scripts/run_pass3_workmachine.sh p1_p3_p4_qwen7b
#   HF_TOKEN=hf_... bash scripts/run_pass3_workmachine.sh p1_p3_p4_llama8b
#   bash scripts/run_pass3_workmachine.sh p5_quality_qwen7b
#   HF_TOKEN=hf_... bash scripts/run_pass3_workmachine.sh p5_quality_llama8b
#   HF_TOKEN=hf_... bash scripts/run_pass3_workmachine.sh p6_streaming_7b8b
#   HF_TOKEN=hf_... bash scripts/run_pass3_workmachine.sh p7_runtime_7b8b
#   HF_TOKEN=hf_... bash scripts/run_pass3_workmachine.sh all_7b8b

set -euo pipefail
export PYTHONPATH="src:${PYTHONPATH:-}"

STAGE="${1:-self_tests}"
PY="${PYTHON:-.venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
fi

SEED="${SEED:-20261212}"
DEVICE="${DEVICE:-cuda}"
DTYPE="${DTYPE:-bfloat16}"
QWEN7B="${QWEN7B:-Qwen/Qwen2.5-7B-Instruct}"
LLAMA8B="${LLAMA8B:-meta-llama/Llama-3.1-8B-Instruct}"
EXTRA_MODEL="${EXTRA_MODEL:-}"
N_PROMPTS_4K="${N_PROMPTS_4K:-100}"
N_PROMPTS_8K="${N_PROMPTS_8K:-100}"
N_PROMPTS_32K="${N_PROMPTS_32K:-30}"

mkdir -p output/pass3 output/verification

run_self_tests() {
  echo "=== [Pass 3 Stage 0] P0 Audit + Theory (D3a/D3b) + P2 PackedCache Parity ==="
  "$PY" -B scripts/run_pass3_p0_audit.py
  "$PY" -B scripts/verify_theory.py --seed 20261207 --out output/verification/theory_verification.json
  PYTHONPATH=src "$PY" -B -m cast3.packed_cache
  "$PY" -B scripts/cast3_geometry_diagnostic.py --audit-tests --out output/verification/diagnostic_audit_4096.json
}

run_p1_p3_p4_model() {
  local model_id="$1"
  local tag="$2"
  for L in 4096 8192 32768; do
    echo "=== [Pass 3 P1/P3/P4] ${tag} @ ${L} tokens ==="
    "$PY" -B scripts/run_pass3_p1_p3_p4_offline.py \
      --model "$model_id" --max-length "$L" --max-layers 6 \
      --device "$DEVICE" --dtype "$DTYPE" --seed "$SEED" \
      --out "output/pass3/p1_p3_p4_${tag}_${L}.json"
  done
}

run_p5_quality_model() {
  local model_id="$1"
  local tag="$2"
  echo "=== [Pass 3 P5 Live Quality Gate] ${tag} @ 4K (n=${N_PROMPTS_4K}, 25% B + factorial) ==="
  "$PY" -B scripts/run_pass3_p5_live_quality.py \
    --model "$model_id" --max-length 4096 --target-byte-ratio 0.25 \
    --n-prompts "$N_PROMPTS_4K" --benchmark-source hybrid --include-factorial \
    --device "$DEVICE" --dtype "$DTYPE" --seed "$SEED" \
    --out "output/pass3/p5_quality_${tag}_4096_b25.json"

  echo "=== [Pass 3 P5 Live Quality Gate] ${tag} @ 4K (n=50, 20% B matched low-budget) ==="
  "$PY" -B scripts/run_pass3_p5_live_quality.py \
    --model "$model_id" --max-length 4096 --target-byte-ratio 0.20 \
    --n-prompts 50 --benchmark-source hybrid \
    --device "$DEVICE" --dtype "$DTYPE" --seed "$SEED" \
    --out "output/pass3/p5_quality_${tag}_4096_b20.json"

  echo "=== [Pass 3 P5 Live Quality Gate] ${tag} @ 8K (n=${N_PROMPTS_8K}, 25% B) ==="
  "$PY" -B scripts/run_pass3_p5_live_quality.py \
    --model "$model_id" --max-length 8192 --target-byte-ratio 0.25 \
    --n-prompts "$N_PROMPTS_8K" --benchmark-source hybrid \
    --device "$DEVICE" --dtype "$DTYPE" --seed "$SEED" \
    --out "output/pass3/p5_quality_${tag}_8192_b25.json"

  echo "=== [Pass 3 P5 Live Quality Gate] ${tag} @ 32K (n=${N_PROMPTS_32K}, 25% B) ==="
  "$PY" -B scripts/run_pass3_p5_live_quality.py \
    --model "$model_id" --max-length 32768 --target-byte-ratio 0.25 \
    --n-prompts "$N_PROMPTS_32K" --benchmark-source ruler \
    --device "$DEVICE" --dtype "$DTYPE" --seed "$SEED" \
    --out "output/pass3/p5_quality_${tag}_32768_b25.json"
}

run_p6_streaming_all() {
  for pair in "$QWEN7B qwen7b" "$LLAMA8B llama8b"; do
    read -r mid tag <<< "$pair"
    echo "=== [Pass 3 P6 Streaming] ${tag} 4x2048 (8K) ==="
    "$PY" -B scripts/run_pass3_p6_streaming.py \
      --model "$mid" --n-blocks 4 --tokens-per-block 2048 --target-byte-ratio 0.25 \
      --device "$DEVICE" --dtype "$DTYPE" --seed "$SEED" \
      --out "output/pass3/p6_streaming_${tag}_4x2048.json"
    echo "=== [Pass 3 P6 Streaming] ${tag} 8x4096 (32K) ==="
    "$PY" -B scripts/run_pass3_p6_streaming.py \
      --model "$mid" --n-blocks 8 --tokens-per-block 4096 --target-byte-ratio 0.25 \
      --device "$DEVICE" --dtype "$DTYPE" --seed "$SEED" \
      --out "output/pass3/p6_streaming_${tag}_8x4096.json"
  done
}

run_p7_runtime_all() {
  for pair in "$QWEN7B qwen7b" "$LLAMA8B llama8b"; do
    read -r mid tag <<< "$pair"
    for L in 4096 8192 32768; do
      echo "=== [Pass 3 P7 Runtime & Capacity Gate] ${tag} @ ${L} ==="
      "$PY" -B scripts/run_pass3_p7_runtime_gate.py \
        --model "$mid" --seq-len "$L" --target-byte-ratio 0.25 \
        --measure-gen-lens 128,512 \
        --device "$DEVICE" --dtype "$DTYPE" --seed "$SEED" \
        --out "output/pass3/p7_runtime_${tag}_${L}.json"
    done
  done
}

case "$STAGE" in
  self_tests)
    run_self_tests
    ;;
  p1_p3_p4_qwen7b)
    run_p1_p3_p4_model "$QWEN7B" qwen7b
    ;;
  p1_p3_p4_llama8b)
    run_p1_p3_p4_model "$LLAMA8B" llama8b
    ;;
  p5_quality_qwen7b)
    run_p5_quality_model "$QWEN7B" qwen7b
    ;;
  p5_quality_llama8b)
    run_p5_quality_model "$LLAMA8B" llama8b
    ;;
  p6_streaming_7b8b)
    run_p6_streaming_all
    ;;
  p7_runtime_7b8b)
    run_p7_runtime_all
    ;;
  p5_extra_model)
    if [ -z "$EXTRA_MODEL" ]; then
      echo "Set EXTRA_MODEL=<hf_model_id> (e.g., mistralai/Mistral-7B-Instruct-v0.3) to run an extra independent model family."
      exit 1
    fi
    run_p1_p3_p4_model "$EXTRA_MODEL" extra_model
    run_p5_quality_model "$EXTRA_MODEL" extra_model
    ;;
  all_7b8b)
    run_self_tests
    run_p1_p3_p4_model "$QWEN7B" qwen7b
    run_p1_p3_p4_model "$LLAMA8B" llama8b
    run_p7_runtime_all
    run_p6_streaming_all
    run_p5_quality_model "$QWEN7B" qwen7b
    run_p5_quality_model "$LLAMA8B" llama8b
    echo "=== ALL PASS 3 7B/8B GPU STAGES COMPLETE ==="
    ;;
  *)
    echo "Unknown stage: $STAGE"
    echo "Valid stages: self_tests | p1_p3_p4_qwen7b | p1_p3_p4_llama8b | p5_quality_qwen7b | p5_quality_llama8b | p6_streaming_7b8b | p7_runtime_7b8b | p5_extra_model | all_7b8b"
    exit 1
    ;;
esac
