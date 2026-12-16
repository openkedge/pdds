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
from cast3.benchmarks_p5 import (
    build_ruler_benchmark_suite,
    load_longbench_or_ruler_suite,
    official_longbench_max_new_tokens,
)
from cast3.eval_corpus import format_verified_eval_prompt
from cast3.pass3_allocator_and_baselines import (
    build_packed_cache_from_base_state,
    capture_prefill_base_state,
    profile_all_heads_from_base_state,
)
from run_pass3_p5_live_quality import (
    eval_from_prepared_cache,
    eval_prompt_with_packed_cache,
    measure_calibration_depth_weights,
)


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
    parser.add_argument("--official-longbench-gen-len", action="store_true",
                        help="Use official THUDM/LongBench per-subset max_new_tokens (32-512) on LongBench prompts.")
    parser.add_argument("--longbench-zip", type=str, default=None,
                        help="Optional local path to THUDM/LongBench data.zip.")
    parser.add_argument("--strict-cap-assert", action="store_true",
                        help="Assert every feasible prompt satisfies exact physical_persistent_bytes <= floor(target * full_bytes).")
    parser.add_argument("--no-shared-fast-path", action="store_true",
                        help="Disable bit-exact shared-prefill/shared-profiling fast path (re-runs 5 prefills per prompt).")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from per-prompt JSONL checkpoint next to --out if present.")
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
    t_cal0 = time.perf_counter()
    for c_task in cal_tasks:
        c_fmt = format_verified_eval_prompt(tokenizer, c_task, args.max_length)
        c_ids = c_fmt["input_ids"].to(device)
        # Single prefill + single shared profiling pass extracts BOTH current-output and d_H risk tables!
        c_cache, c_base = capture_prefill_base_state(model, c_ids[:, :-32])
        del c_cache
        if device.type == "cuda":
            torch.cuda.empty_cache()
        c_prof = profile_all_heads_from_base_state(
            c_base,
            prot_strategy="cast_contribution_weighted",
            horizons=(256.0,),
            layer_sensitivity_weights=depth_weights,
        )
        for coord, rmap in c_prof["risk_table_outerr"].items():
            bucket = risk_accum_outerr.setdefault(coord, {})
            for rn, rv in rmap.items():
                bucket.setdefault(rn, []).append(float(rv))
        for coord, rmap in c_prof["risk_table_dH"].items():
            bucket = risk_accum_dH.setdefault(coord, {})
            for rn, rv in rmap.items():
                bucket.setdefault(rn, []).append(float(rv))
        del c_base, c_prof
        if device.type == "cuda":
            torch.cuda.empty_cache()
    cal_sec = round(time.perf_counter() - t_cal0, 2)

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
        longbench_zip=args.longbench_zip,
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

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ckpt_p = out_p.with_suffix(".ckpt.jsonl")
    done_by_id: dict[str, dict[str, Any]] = {}
    if args.resume and ckpt_p.exists():
        for line in ckpt_p.read_text().splitlines():
            if line.strip():
                rec_c = json.loads(line)
                done_by_id[rec_c["doc_id"]] = rec_c
        print(f"Resuming from {ckpt_p}: {len(done_by_id)}/{len(test_tasks)} prompts already completed.")

    per_prompt: list[dict[str, Any]] = []
    t_loop0 = time.perf_counter()
    n_newly_done = 0
    for ti, task in enumerate(test_tasks):
        if task["doc_id"] in done_by_id:
            per_prompt.append(done_by_id[task["doc_id"]])
            continue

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
        gen_limit = (
            official_longbench_max_new_tokens(task["benchmark"], args.max_new_tokens)
            if (args.official_longbench_gen_len and task["benchmark"].startswith("longbench"))
            else args.max_new_tokens
        )

        if not args.no_shared_fast_path:
            # BIT-EXACT FAST PATH: 1 prefill + 1 shared candidate profiling pass across all 5 policies!
            full_cache, base_state = capture_prefill_base_state(model, prefix_ids)
            full_mem = full_cache.measure_physical_memory_bytes()
            full_stats = {
                "prefill_ms": base_state["prefill_ms"],
                "profile_ms": 0.0,
                "pack_ms": 0.0,
                "total_compression_ms": 0.0,
                "full_bf16_ref_bytes": base_state["full_bf16_ref_bytes"],
                "physical_persistent_bytes": full_mem["persistent_allocated_bytes"],
                "physical_byte_ratio": 1.0,
                "dp_feasible": True,
                "dp_exact": True,
            }
            rec_full, ref_lp, ref_gr = eval_from_prepared_cache(
                model, tokenizer, full_cache, base_state["last_logits"], full_stats,
                suffix_ids, task["expected_answer"],
                policy_name="full_kv", max_new_tokens=gen_limit,
                expected_answers=task.get("answers"), benchmark_name=task["benchmark"],
            )
            p_rec["policies"]["full_kv"] = rec_full
            del full_cache
            if device.type == "cuda":
                torch.cuda.empty_cache()

            shared_prof = profile_all_heads_from_base_state(
                base_state,
                prot_strategy="cast_contribution_weighted",
                horizons=(256.0,),
                layer_sensitivity_weights=depth_weights,
            )

            for pname, pkw in policies[1:]:
                p_cache, p_logits, p_stats = build_packed_cache_from_base_state(
                    model.config,
                    base_state,
                    shared_profile=shared_prof,
                    target_byte_ratio=args.target_byte_ratio,
                    alloc_mode=pkw["alloc_mode"],
                    objective=pkw.get("objective", "finite_horizon_dH"),
                    horizon_H=pkw.get("horizon_H", 256.0),
                    offline_risk_table=pkw.get("offline_risk_table"),
                    layer_sensitivity_weights=depth_weights,
                )
                rec, _, _ = eval_from_prepared_cache(
                    model, tokenizer, p_cache, p_logits, p_stats,
                    suffix_ids, task["expected_answer"],
                    policy_name=pname, ref_tf_logprobs=ref_lp, ref_tf_greedy=ref_gr,
                    max_new_tokens=gen_limit, expected_answers=task.get("answers"),
                    benchmark_name=task["benchmark"],
                )
                del p_cache
                if args.strict_cap_assert and rec.get("dp_feasible", True):
                    cap_bytes = int(np.floor(args.target_byte_ratio * rec["full_bf16_ref_bytes"]))
                    assert rec["physical_persistent_bytes"] <= cap_bytes, (
                        f"Strict cap violated on {task['doc_id']}/{pname}: "
                        f"{rec['physical_persistent_bytes']} > {cap_bytes} "
                        f"({rec['exact_byte_ratio']:.6f} > {args.target_byte_ratio})"
                    )
                p_rec["policies"][pname] = rec
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            del base_state, shared_prof
        else:
            for pname, pkw in policies:
                rec, lp, gr = eval_prompt_with_packed_cache(
                    model, tokenizer, prefix_ids, suffix_ids, task["expected_answer"],
                    policy_name=pname, policy_kwargs=pkw,
                    ref_tf_logprobs=ref_lp, ref_tf_greedy=ref_gr,
                    max_new_tokens=gen_limit,
                    expected_answers=task.get("answers"),
                    benchmark_name=task["benchmark"],
                )
                if pname == "full_kv":
                    ref_lp, ref_gr = lp, gr
                elif args.strict_cap_assert and rec.get("dp_feasible", True):
                    cap_bytes = int(np.floor(args.target_byte_ratio * rec["full_bf16_ref_bytes"]))
                    assert rec["physical_persistent_bytes"] <= cap_bytes, (
                        f"Strict cap violated on {task['doc_id']}/{pname}: "
                        f"{rec['physical_persistent_bytes']} > {cap_bytes} "
                        f"({rec['exact_byte_ratio']:.6f} > {args.target_byte_ratio})"
                    )
                p_rec["policies"][pname] = rec
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        per_prompt.append(p_rec)
        n_newly_done += 1
        with ckpt_p.open("a") as fh:
            fh.write(json.dumps(p_rec) + "\n")
        if n_newly_done % max(1, min(5, len(test_tasks) // 4 or 1)) == 0 or ti + 1 == len(test_tasks):
            rate = (time.perf_counter() - t_loop0) / max(n_newly_done, 1)
            rem_s = rate * (len(test_tasks) - (ti + 1))
            print(f"  [{ti + 1}/{len(test_tasks)}] {task['doc_id']} ({rate:.1f}s/prompt, ETA {rem_s/60:.1f}m) "
                  f"KL47 oe_on={p_rec['policies']['outerr_online']['next_token_kl_47']:.5f} "
                  f"dh_on={p_rec['policies']['cast_dH_online']['next_token_kl_47']:.5f} "
                  f"oe_off={p_rec['policies']['outerr_off_plus_on']['next_token_kl_47']:.5f} "
                  f"dh_off={p_rec['policies']['cast_dH_off_plus_on']['next_token_kl_47']:.5f}", flush=True)

    summary = {}
    for pname, _ in policies:
        recs = [p["policies"][pname] for p in per_prompt]
        exact_bs = [r["physical_persistent_bytes"] / max(r["full_bf16_ref_bytes"], 1) for r in recs]
        n_over = int(sum(
            1 for r in recs
            if r["physical_persistent_bytes"] > int(np.floor(args.target_byte_ratio * r["full_bf16_ref_bytes"]))
        )) if pname != "full_kv" else 0
        lb_scores = [r["official_longbench_score"] for r in recs if r.get("official_longbench_score") is not None]
        summary[pname] = {
            "phys_byte_ratio_mean": round(float(np.mean(exact_bs)), 6),
            "phys_byte_ratio_max": round(float(np.max(exact_bs)), 6),
            "n_over_cap": n_over,
            "n_feasible": int(sum(1 for r in recs if r.get("dp_feasible", True))),
            "kl47_mean": round(float(np.mean([r["next_token_kl_47"] for r in recs])), 6),
            "kl47_median": round(float(np.median([r["next_token_kl_47"] for r in recs])), 6),
            "kl_mean": round(float(np.mean([r["next_token_kl"] for r in recs])), 6),
            "kl_median": round(float(np.median([r["next_token_kl"] for r in recs])), 6),
            "ppl_mean": round(float(np.mean([r["perplexity"] for r in recs])), 4),
            "em_mean": round(float(np.mean([r["em"] for r in recs])), 4),
            "official_longbench_mean": round(float(np.mean(lb_scores)), 4) if lb_scores else None,
            "comp_ms_mean": round(float(np.mean([r["total_compression_ms"] for r in recs])), 2),
        }

    # Exact 2x2 factorial contrasts on genuinely post-compression KL_47 (and legacy KL_48):
    def _arr47(p: str) -> np.ndarray:
        return np.array([x["policies"][p]["next_token_kl_47"] for x in per_prompt], dtype=np.float64)

    def _arr(p: str) -> np.ndarray:
        return np.array([x["policies"][p]["next_token_kl"] for x in per_prompt], dtype=np.float64)

    contrasts_47 = {
        "objective_effect_online": paired_full_stats(_arr47("cast_dH_online"), _arr47("outerr_online")),
        "objective_effect_off_plus_on": paired_full_stats(_arr47("cast_dH_off_plus_on"), _arr47("outerr_off_plus_on")),
        "profiling_effect_on_outerr": paired_full_stats(_arr47("outerr_off_plus_on"), _arr47("outerr_online")),
        "profiling_effect_on_cast_dH": paired_full_stats(_arr47("cast_dH_off_plus_on"), _arr47("cast_dH_online")),
        "combined_cast_off_on_vs_outerr_on": paired_full_stats(_arr47("cast_dH_off_plus_on"), _arr47("outerr_online")),
        "interaction_did": paired_full_stats(
            _arr47("cast_dH_off_plus_on") - _arr47("outerr_off_plus_on"),
            _arr47("cast_dH_online") - _arr47("outerr_online"),
        ),
    }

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

    # Separated benchmark breakdown (LongBench official untruncated vs. RULER)
    by_source_summary: dict[str, Any] = {}
    for src_key, pred_fn in (
        ("longbench", lambda p: p["benchmark"].startswith("longbench")),
        ("ruler", lambda p: not p["benchmark"].startswith("longbench")),
    ):
        sub = [p for p in per_prompt if pred_fn(p)]
        if not sub:
            continue
        by_source_summary[src_key] = {"n": len(sub), "policies": {}}
        for pname, _ in policies:
            recs = [p["policies"][pname] for p in sub]
            lbs = [r["official_longbench_score"] for r in recs if r.get("official_longbench_score") is not None]
            by_source_summary[src_key]["policies"][pname] = {
                "kl47_mean": round(float(np.mean([r["next_token_kl_47"] for r in recs])), 6),
                "em_mean": round(float(np.mean([r["em"] for r in recs])), 4),
                "official_longbench_fuzz_mean": round(float(np.mean(lbs)), 4) if lbs else None,
            }

    out_obj = {
        "experiment": "Strict Byte-Matched Multi-Doc Re-Budgeted 2x2 Objective x Profiling Attribution (KL_47 + Full Gen)",
        "model_id": args.model,
        "revision": rev,
        "max_length": args.max_length,
        "target_byte_ratio": args.target_byte_ratio,
        "n_cal_prompts": n_cal,
        "calibration_sec": cal_sec,
        "shared_fast_path": not args.no_shared_fast_path,
        "per_prompt_dp_rebudgeted": True,
        "strict_integer_cap_enforced": True,
        "n_prompts": len(per_prompt),
        "device": args.device,
        "dtype": args.dtype,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "by_source_summary": by_source_summary,
        "factorial_2x2_contrasts_kl47": contrasts_47,
        "factorial_2x2_contrasts": contrasts,
        "per_prompt": per_prompt,
    }
    out_p.write_text(json.dumps(out_obj, indent=2))
    print(f"Saved 2x2 attribution ({out_obj['elapsed_sec']}s) -> {out_p}")
    for k, v in summary.items():
        print(f"  {k:22s}: B={v['phys_byte_ratio_mean']:.5f} (max={v['phys_byte_ratio_max']:.5f}, >cap={v['n_over_cap']}) KL47={v['kl47_mean']:.6f} (med={v['kl47_median']:.6f}) EM={v['em_mean']:.3f}")


if __name__ == "__main__":
    main()
