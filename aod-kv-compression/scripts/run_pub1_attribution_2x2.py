#!/usr/bin/env python3
"""Publication Pass 1 (Task 4): Focused 2x2 Controlled Attribution Experiment.

Holds strictly fixed:
  - Candidate representations (8-candidate uniform-length menu)
  - Quantizer (group-32 asymmetric uint8 KIVI axes + admissible value projection)
  - Residual-protection budgets (+1% BF16 overlay) & protection scorer (CAST contrib-weighted)
  - Empirical depth weights (calibrated once on disjoint calibration prompt)
  - Disjoint calibration prompt & exact Pareto-pruned discrete MCKP DP solver
  - Physical byte budget (default 25.0% BF16 bytes) & identical held-out test prompts

Evaluates the exact 2x2 factorial design:
  1. (current_output_error, online)
  2. (finite_horizon_dH,    online)
  3. (current_output_error, offline_plus_online)
  4. (finite_horizon_dH,    offline_plus_online)

Priority CUDA work-machine commands (RTX 3090 / >=24 GB VRAM):
  # Qwen2.5-7B 32K (n=30 RULER):
  python -B scripts/run_pub1_attribution_2x2.py \
      --model Qwen/Qwen2.5-7B-Instruct --max-length 32768 --n-prompts 30 \
      --benchmark-source ruler --out output/pass3/pub1_attr_2x2_qwen7b_32768.json

  # Llama-3.1-8B 8K (n=100 LongBench+RULER):
  python -B scripts/run_pub1_attribution_2x2.py \
      --model meta-llama/Llama-3.1-8B-Instruct --max-length 8192 --n-prompts 100 \
      --benchmark-source hybrid --out output/pass3/pub1_attr_2x2_llama8b_8192.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_pub1_artifacts import paired_full_stats
from cast3.benchmarks_p5 import build_ruler_benchmark_suite, load_longbench_or_ruler_suite
from cast3.eval_corpus import format_verified_eval_prompt
from cast3.pass3_allocator_and_baselines import compress_prefill_into_packed_cache
from run_pass3_p5_live_quality import eval_prompt_with_packed_cache, measure_calibration_depth_weights


def _get_dtype(s: str) -> torch.dtype:
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[s]


def main() -> None:
    parser = argparse.ArgumentParser(description="Publication Pass 1 Task 4: 2x2 Objective x Profiling Attribution")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--target-byte-ratio", type=float, default=0.25)
    parser.add_argument("--n-prompts", type=int, default=10)
    parser.add_argument("--n-cal-prompts", type=int, default=5,
                        help="Number of disjoint calibration prompts averaged to form the multi-document offline risk table.")
    parser.add_argument("--benchmark-source", type=str, default="ruler", choices=["ruler", "longbench", "hybrid"])
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device)
    dtype = _get_dtype(args.dtype)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    rev = getattr(model.config, "_commit_hash", "") or ""

    # Multi-document disjoint calibration (Publication Pass 2 Section 5):
    # Average per-head risk tables across `n_cal_prompts` disjoint calibration documents (frozen before held-out test!)
    # and re-budget per test prompt via exact discrete MCKP DP at the prompt's actual `(T_hist, obs_len)`.
    n_cal = max(1, int(args.n_cal_prompts))
    cal_tasks = build_ruler_benchmark_suite(split="calibration", n_prompts=n_cal, target_tokens=args.max_length, seed=args.seed)
    cal_fmt0 = format_verified_eval_prompt(tokenizer, cal_tasks[0], args.max_length)
    depth_weights = measure_calibration_depth_weights(model, cal_fmt0["input_ids"].to(device))

    risk_accum_outerr: dict[tuple[int, int], dict[str, list[float]]] = {}
    risk_accum_dH: dict[tuple[int, int], dict[str, list[float]]] = {}
    for c_task in cal_tasks:
        c_fmt = format_verified_eval_prompt(tokenizer, c_task, args.max_length)
        c_ids = c_fmt["input_ids"].to(device)
        _, _, st_oe = compress_prefill_into_packed_cache(
            model, c_ids[:, :-32],
            target_byte_ratio=args.target_byte_ratio,
            objective="current_output_error",
            prot_strategy="cast_contribution_weighted",
            alloc_mode="online_vectorized",
            layer_sensitivity_weights=depth_weights,
        )
        for coord, rmap in st_oe["exported_risk_table"].items():
            bucket = risk_accum_outerr.setdefault(coord, {})
            for rn, rv in rmap.items():
                bucket.setdefault(rn, []).append(float(rv))

        _, _, st_dh = compress_prefill_into_packed_cache(
            model, c_ids[:, :-32],
            target_byte_ratio=args.target_byte_ratio,
            objective="finite_horizon_dH", horizon_H=256.0,
            prot_strategy="cast_contribution_weighted",
            alloc_mode="online_vectorized",
            layer_sensitivity_weights=depth_weights,
        )
        for coord, rmap in st_dh["exported_risk_table"].items():
            bucket = risk_accum_dH.setdefault(coord, {})
            for rn, rv in rmap.items():
                bucket.setdefault(rn, []).append(float(rv))
        if device.type == "cuda":
            torch.cuda.empty_cache()

    offline_risk_outerr = {
        coord: {rn: float(np.mean(vals)) for rn, vals in rmap.items()}
        for coord, rmap in risk_accum_outerr.items()
    }
    offline_risk_dH = {
        coord: {rn: float(np.mean(vals)) for rn, vals in rmap.items()}
        for coord, rmap in risk_accum_dH.items()
    }

    # Held-out test prompts (strictly disjoint seed & split)
    test_tasks = load_longbench_or_ruler_suite(
        source=args.benchmark_source, split="test",
        n_prompts=args.n_prompts, target_tokens=args.max_length, seed=args.seed,
    )

    policies: list[tuple[str, dict[str, Any]]] = [
        ("full_kv", {"alloc_mode": "full_kv"}),
        ("outerr_online", {
            "alloc_mode": "online_vectorized", "target_byte_ratio": args.target_byte_ratio,
            "objective": "current_output_error", "prot_strategy": "cast_contribution_weighted",
            "layer_sensitivity_weights": depth_weights,
        }),
        ("cast_dH_online", {
            "alloc_mode": "online_vectorized", "target_byte_ratio": args.target_byte_ratio,
            "objective": "finite_horizon_dH", "horizon_H": 256.0,
            "prot_strategy": "cast_contribution_weighted",
            "layer_sensitivity_weights": depth_weights,
        }),
        ("outerr_off_plus_on", {
            "alloc_mode": "offline_plus_online_prot", "target_byte_ratio": args.target_byte_ratio,
            "offline_risk_table": offline_risk_outerr, "prot_strategy": "cast_contribution_weighted",
            "layer_sensitivity_weights": depth_weights,
        }),
        ("cast_dH_off_plus_on", {
            "alloc_mode": "offline_plus_online_prot", "target_byte_ratio": args.target_byte_ratio,
            "offline_risk_table": offline_risk_dH, "prot_strategy": "cast_contribution_weighted",
            "layer_sensitivity_weights": depth_weights,
        }),
    ]

    per_prompt: list[dict[str, Any]] = []
    for ti, task in enumerate(test_tasks):
        fmt = format_verified_eval_prompt(tokenizer, task, args.max_length)
        full_ids = fmt["input_ids"].to(device)
        s_len = min(48, max(16, full_ids.shape[1] // 10))
        prefix_ids, suffix_ids = full_ids[:, :-s_len], full_ids[:, -s_len:]

        p_rec: dict[str, Any] = {
            "doc_id": task["doc_id"],
            "benchmark": task["benchmark"],
            "category": task["category"],
            "seq_len": int(full_ids.shape[1]),
            "policies": {},
        }
        ref_lp = ref_gr = None
        for pname, pkw in policies:
            rec, lp, gr = eval_prompt_with_packed_cache(
                model, tokenizer, prefix_ids, suffix_ids, task["expected_answer"],
                policy_name=pname, policy_kwargs=pkw,
                ref_tf_logprobs=ref_lp, ref_tf_greedy=ref_gr,
                max_new_tokens=args.max_new_tokens,
            )
            if pname == "full_kv":
                ref_lp, ref_gr = lp, gr
            p_rec["policies"][pname] = rec
            if device.type == "cuda":
                torch.cuda.empty_cache()
        per_prompt.append(p_rec)

    summary = {}
    for pname, _ in policies:
        recs = [p["policies"][pname] for p in per_prompt]
        summary[pname] = {
            "phys_byte_ratio_mean": round(float(np.mean([r["physical_byte_ratio"] for r in recs])), 4),
            "kl_mean": round(float(np.mean([r["next_token_kl"] for r in recs])), 6),
            "kl_median": round(float(np.median([r["next_token_kl"] for r in recs])), 6),
            "ppl_mean": round(float(np.mean([r["perplexity"] for r in recs])), 4),
            "em_mean": round(float(np.mean([r["em"] for r in recs])), 4),
            "comp_ms_mean": round(float(np.mean([r["total_compression_ms"] for r in recs])), 2),
        }

    # Exact 2x2 factorial contrasts:
    # 1. Objective main effect (online):     cast_dH_online - outerr_online
    # 2. Objective main effect (off+on):     cast_dH_off_plus_on - outerr_off_plus_on
    # 3. Regularization effect (OutErr):     outerr_off_plus_on - outerr_online
    # 4. Regularization effect (CAST dH):    cast_dH_off_plus_on - cast_dH_online
    # 5. Combined effect:                    cast_dH_off_plus_on - outerr_online
    # 6. Interaction (DiD):                  (cast_dH_off_plus_on - outerr_off_plus_on) - (cast_dH_online - outerr_online)
    def _arr(p: str) -> np.ndarray:
        return np.array([x["policies"][p]["next_token_kl"] for x in per_prompt], dtype=np.float64)

    contrasts = {
        "objective_effect_online": paired_full_stats(_arr("cast_dH_online"), _arr("outerr_online")),
        "objective_effect_off_plus_on": paired_full_stats(_arr("cast_dH_off_plus_on"), _arr("outerr_off_plus_on")),
        "profiling_effect_on_outerr": paired_full_stats(_arr("outerr_off_plus_on"), _arr("outerr_online")),
        "profiling_effect_on_cast_dH": paired_full_stats(_arr("cast_dH_off_plus_on"), _arr("cast_dH_online")),
        "combined_cast_off_on_vs_outerr_on": paired_full_stats(_arr("cast_dH_off_plus_on"), _arr("outerr_online")),
        "interaction_did": paired_full_stats(
            _arr("cast_dH_off_plus_on") - _arr("outerr_off_plus_on"),
            _arr("cast_dH_online") - _arr("outerr_online"),
        ),
    }

    out_obj = {
        "experiment": "Publication Pass 2 — Multi-Doc Re-Budgeted 2x2 Objective x Profiling Attribution",
        "model_id": args.model,
        "revision": rev,
        "max_length": args.max_length,
        "target_byte_ratio": args.target_byte_ratio,
        "n_cal_prompts": n_cal,
        "per_prompt_dp_rebudgeted": True,
        "n_prompts": len(per_prompt),
        "device": args.device,
        "dtype": args.dtype,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "factorial_2x2_contrasts": contrasts,
        "per_prompt": per_prompt,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, indent=2))
    print(f"Saved 2x2 attribution ({out_obj['elapsed_sec']}s) -> {out_p}")
    for k, v in summary.items():
        print(f"  {k:22s}: B={v['phys_byte_ratio_mean']:.4f} KL={v['kl_mean']:.6f} (med={v['kl_median']:.6f}) EM={v['em_mean']:.3f}")


if __name__ == "__main__":
    main()
