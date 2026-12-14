#!/usr/bin/env python3
"""Workstream H Runner: Layer-Specific Attention Perturbation & Error Allocation (Theorem 3).

Usage:
  # Fast dummy-model self-test (CPU, <1s):
  python3 scripts/run_layer_sensitivity.py --self-test

  # Pretrained model on GPU work machine (e.g., Qwen2.5-7B-Instruct or Llama-3.1-8B-Instruct):
  python3 scripts/run_layer_sensitivity.py --model Qwen/Qwen2.5-7B-Instruct --max-length 4096 \\
      --device cuda --dtype bfloat16 --out output/sensitivity/qwen7b_4k_sensitivity.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cast3.eval_corpus import build_verifiable_long_context_suite, get_heldout_documents
from cast3.layer_sensitivity import (
    measure_layer_sensitivities,
    run_layer_sensitivity_self_test,
    solve_layer_error_allocation,
)
from cast3.trace_capture import PINNED_MODELS, load_model_and_tokenizer_with_rope


def main() -> None:
    ap = argparse.ArgumentParser(description="Workstream H: Layer-Specific Sensitivity & Error Allocation.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--revision", type=str, default="")
    ap.add_argument("--layers", type=int, nargs="*", default=None, help="Layers to sweep (default: all layers).")
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--n-directions", type=int, default=4)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", type=str, default="bfloat16" if torch.cuda.is_available() else "float32",
                    choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--rope-scaling", type=str, default="auto", choices=["auto", "native", "yarn"])
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--out", type=str, default="output/sensitivity/layer_sensitivity.json")
    args = ap.parse_args()

    if args.self_test:
        res = run_layer_sensitivity_self_test()
        print(json.dumps(res, indent=2))
        return

    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    revision = args.revision or PINNED_MODELS.get(args.model, {}).get("revision")
    model, tokenizer, revision = load_model_and_tokenizer_with_rope(
        args.model, revision=revision, max_length=args.max_length,
        device=args.device, dtype=dtype_map[args.dtype], rope_scaling_mode=args.rope_scaling,
    )

    if args.max_length > 2048:
        suite = build_verifiable_long_context_suite(target_tokens=args.max_length, seed=args.seed)
        docs = {str(x["doc_id"]): str(x["full_text"]) for x in suite[:2]}
    else:
        docs = get_heldout_documents()

    per_doc = {}
    for doc_id, text in docs.items():
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_length)["input_ids"].to(args.device)
        print(f"Measuring layer sensitivities on '{doc_id}' (seq_len={ids.shape[1]})...")
        per_doc[doc_id] = measure_layer_sensitivities(
            model, ids, layers=args.layers, n_directions=args.n_directions, seed=args.seed
        )

    # Aggregate mean empirical w_linf across documents
    layer_keys = list(next(iter(per_doc.values()))["per_layer"].keys())
    agg_w = {}
    for lk in layer_keys:
        ws = [per_doc[d]["per_layer"][lk]["empirical_w_linf"] for d in per_doc]
        dks = [per_doc[d]["per_layer"][lk]["eps_sweep"][0]["downstream_dK_per_eps"] for d in per_doc]
        agg_w[lk] = {
            "empirical_w_linf_mean": round(float(sum(ws) / len(ws)), 5),
            "downstream_dK_per_eps_mean": round(float(sum(dks) / len(dks)), 4),
        }

    payload = {
        "model_id": args.model,
        "revision": revision,
        "max_length": args.max_length,
        "aggregated_sensitivity": agg_w,
        "per_document": per_doc,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved layer sensitivity report to {out_p}")


if __name__ == "__main__":
    main()
