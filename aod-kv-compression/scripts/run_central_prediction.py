#!/usr/bin/env python3
"""Workstream E Runner: Test the Central CAST Prediction (Historical-Only vs Append-Observational Risk).

Usage:
  # Fast synthetic multi-regime test (CPU, <3s):
  python3 scripts/run_central_prediction.py --synthetic --out output/verification/central_prediction_synthetic.json

  # Pretrained model on GPU work machine (trace-level + full-model KL/greedy correlation):
  python3 scripts/run_central_prediction.py --model Qwen/Qwen2.5-7B-Instruct --layers 0 7 15 23 27 \\
      --max-length 4096 --device cuda --dtype bfloat16 --out output/atlas/central_prediction_qwen7b_4k.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cast3.central_prediction import (
    evaluate_central_prediction_on_trace,
    summarize_predictive_power_document_bootstrap,
)
from cast3.eval_corpus import build_verifiable_long_context_suite, get_heldout_documents
from cast3.trace_capture import PINNED_MODELS, capture_pretrained_traces, generate_synthetic_suite


def main() -> None:
    ap = argparse.ArgumentParser(description="Workstream E: Central CAST Prediction Test.")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--revision", type=str, default="")
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 4, 8, 12, 16, 20, 23])
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", type=str, default="bfloat16" if torch.cuda.is_available() else "float32",
                    choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--rope-scaling", type=str, default="auto", choices=["auto", "native", "yarn"])
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--out", type=str, default="output/verification/central_prediction_synthetic.json")
    args = ap.parse_args()

    all_records = []
    if args.synthetic:
        for s_off in range(4):
            traces = generate_synthetic_suite(seed=args.seed + s_off, seq_len=384)
            for tr in traces:
                tr.doc_id = f"{tr.doc_id}_doc{s_off}"
                all_records.extend(evaluate_central_prediction_on_trace(tr, kv_head=0, seed=args.seed + s_off))
    else:
        dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
        revision = args.revision or PINNED_MODELS.get(args.model, {}).get("revision")
        if args.max_length > 2048:
            suite = build_verifiable_long_context_suite(target_tokens=args.max_length, seed=args.seed)
            docs = {str(x["doc_id"]): str(x["full_text"]) for x in suite}
        else:
            docs = get_heldout_documents()
        for doc_id, text in docs.items():
            traces, _ = capture_pretrained_traces(
                args.model, text, args.layers, revision=revision,
                max_length=args.max_length, device=args.device,
                dtype=dtype_map[args.dtype], doc_id=doc_id, rope_scaling_mode=args.rope_scaling,
            )
            for tr in traces:
                for kv_h in range(tr.num_kv_heads):
                    all_records.extend(evaluate_central_prediction_on_trace(tr, kv_h, seed=args.seed))

    summary_compressed = summarize_predictive_power_document_bootstrap(
        all_records, target_key="actual_suffix_err_mean", include_pure_mass_probes=False, seed=args.seed
    )
    summary_with_probes = summarize_predictive_power_document_bootstrap(
        all_records, target_key="actual_suffix_err_mean", include_pure_mass_probes=True, seed=args.seed
    )

    payload = {
        "mode": "synthetic" if args.synthetic else args.model,
        "summary_compressed_only": summary_compressed,
        "summary_including_pure_mass_probes": summary_with_probes,
        "records": all_records,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n")

    print("=== Workstream E: Central CAST Prediction Results ===")
    pr = summary_compressed["zero_output_error_pure_mass_probe"]
    print(f"Zero-output-error pure-mass probe: hist_only_e={pr['hist_only_out_err_max']:.2e} -> actual_suffix_err={pr['actual_suffix_err_mean']:.4f} (predicted by d_H={pr['dH_mean']:.4f})")
    print("\nPredictive correlation with realized common-suffix error (compressed methods, doc-level bootstrap 95% CI):")
    for k, st in summary_compressed["predictors"].items():
        pt = st["point"]
        ci = st.get("doc_bootstrap_ci95", {})
        print(f"  {st['label']:36s} r={pt['pearson_r']:.4f} {ci.get('pearson_r', '')} | rho={pt['spearman_rho']:.4f} | partial_r(|e)={pt['partial_r_given_hist_e']}")
    print(f"\nSaved to {out_p}")


if __name__ == "__main__":
    main()
