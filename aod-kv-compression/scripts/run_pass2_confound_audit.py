#!/usr/bin/env python3
"""Pass 2 Section A: Confound Closure Audit Runner.

Executes two strict scientific audits (usable locally on Qwen2.5-0.5B-Instruct or on GPU for 7B/8B):
  1. Patched Retrieval EM & QA F1 Audit:
       Verifies context truncation preserves the complete question, answer-bearing content,
       and chat-template boundaries across all 5 Pass 2 disjoint test categories
       (retrieval, qa, code, reasoning, multi_turn), requiring full KV to achieve a credible
       reference retrieval result.
  2. Precision-Isolated Layer Sensitivity Audit:
       Runs repeated clean reference executions, eps=0.0 zero-perturbation hook controls,
       multi-direction (isotropic + structured) sweeps across BOTH sub-ULP (0.001, 0.01, 0.05)
       and compression-scale (0.10, 0.25, 0.50, 1.00) epsilons, and compares bfloat16 vs float32
       (and float16 when requested) to isolate the exact physical cause of any numerical floor.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
from typing import Any
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cast3.eval_corpus import build_pass2_disjoint_workloads, format_verified_eval_prompt
from cast3.layer_sensitivity import measure_layer_sensitivities
from cast3.trace_capture import PINNED_MODELS, load_model_and_tokenizer_with_rope


def _normalize_ans(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower()).strip(" .,:;\"'`")


def _score_answer(gen_text: str, expected: str) -> tuple[bool, float]:
    g = _normalize_ans(gen_text)
    e = _normalize_ans(expected)
    if not e:
        return False, 0.0
    em = e in g
    g_toks = set(re.findall(r"[a-z0-9.$_-]+", g))
    e_toks = set(re.findall(r"[a-z0-9.$_-]+", e))
    if not e_toks:
        return em, 1.0 if em else 0.0
    overlap = len(g_toks & e_toks)
    if overlap == 0:
        return em, 0.0
    prec = overlap / max(len(g_toks), 1)
    rec = overlap / max(len(e_toks), 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
    return em, (1.0 if em else round(f1, 4))


def run_retrieval_audit(
    model_id: str,
    revision: str | None,
    max_length: int,
    n_per_category: int,
    device: str,
    dtype_str: str,
    seed: int,
) -> dict[str, Any]:
    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    model, tokenizer, rev = load_model_and_tokenizer_with_rope(
        model_id,
        revision=revision,
        max_length=max_length + 64,
        device=device,
        dtype=dtype_map[dtype_str],
        attn_implementation="sdpa",
    )
    tasks = build_pass2_disjoint_workloads(
        target_tokens=max_length, split="test", seed=seed, n_per_category=n_per_category
    )
    records = []
    by_cat: dict[str, list[float]] = {}
    for task in tasks:
        fmt = format_verified_eval_prompt(tokenizer, task, max_length=max_length, use_chat_template=True)
        inp = fmt["input_ids"].to(device)
        expected = str(task["expected_answer"])
        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = model.generate(
                inp,
                max_new_tokens=24,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ms = (time.perf_counter() - t0) * 1000.0
        gen_ids = out_ids[0, inp.shape[1] :]
        gen_text = str(tokenizer.decode(gen_ids, skip_special_tokens=True)).strip()
        em, f1 = _score_answer(gen_text, expected)
        cat = str(task["category"])
        by_cat.setdefault(cat, []).append(1.0 if em else 0.0)
        rec = {
            "doc_id": task["doc_id"],
            "category": cat,
            "token_len": fmt["token_len"],
            "used_chat_template": fmt["used_chat_template"],
            "answer_in_context": fmt["answer_in_context"],
            "question_preserved": fmt["question_preserved"],
            "chat_boundaries_preserved": fmt["chat_boundaries_preserved"],
            "expected_answer": expected,
            "generated_text": gen_text[:120],
            "exact_match": em,
            "token_f1": f1,
            "gen_ms": round(gen_ms, 1),
        }
        records.append(rec)
        print(
            f"  [RetAudit {cat:10s}] len={fmt['token_len']} guard={fmt['answer_in_context']}/{fmt['question_preserved']}/{fmt['chat_boundaries_preserved']} "
            f"EM={int(em)} F1={f1:.2f} exp={expected!r} got={gen_text[:40]!r}"
        )

    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    all_em = [1.0 if r["exact_match"] else 0.0 for r in records]
    all_f1 = [r["token_f1"] for r in records]
    all_guards = all(
        r["answer_in_context"] and r["question_preserved"] and r["chat_boundaries_preserved"] for r in records
    )
    return {
        "model_id": model_id,
        "revision": rev,
        "max_length": max_length,
        "dtype": dtype_str,
        "n_tasks": len(records),
        "all_prompt_guards_passed": all_guards,
        "overall_full_kv_em": round(float(np.mean(all_em)), 4),
        "overall_full_kv_f1": round(float(np.mean(all_f1)), 4),
        "per_category_em": {c: round(float(np.mean(vs)), 4) for c, vs in by_cat.items()},
        "records": records,
    }


def run_precision_sensitivity_audit(
    model_id: str,
    revision: str | None,
    max_length: int,
    dtypes: list[str],
    layers: list[int] | None,
    n_directions: int,
    device: str,
    seed: int,
) -> dict[str, Any]:
    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    tasks = build_pass2_disjoint_workloads(target_tokens=max_length, split="validation", seed=seed, n_per_category=1)
    task = tasks[0]
    results_by_dtype: dict[str, Any] = {}

    # Sweep BOTH sub-ULP and compression-scale epsilons to isolate floor vs linear regime!
    sub_ulp_eps = (1e-3, 1e-2, 5e-2)
    comp_scale_eps = (0.10, 0.25, 0.50, 1.00)

    for dt in dtypes:
        print(f"\n[SensitivityAudit] Loading {model_id} in {dt} on {device}...")
        model, tokenizer, rev = load_model_and_tokenizer_with_rope(
            model_id,
            revision=revision,
            max_length=max_length + 32,
            device=device,
            dtype=dtype_map[dt],
            attn_implementation="sdpa",
        )
        fmt = format_verified_eval_prompt(tokenizer, task, max_length=max_length, use_chat_template=True)
        inp = fmt["input_ids"].to(device)
        n_layers = int(model.config.num_hidden_layers)
        probe_layers = layers if layers else sorted({0, n_layers // 4, n_layers // 2, n_layers - 1})

        sub_res = measure_layer_sensitivities(
            model, inp, layers=probe_layers, epsilons=sub_ulp_eps,
            n_directions=n_directions, eval_last_k_tokens=16, seed=seed,
        )
        comp_res = measure_layer_sensitivities(
            model, inp, layers=probe_layers, epsilons=comp_scale_eps,
            n_directions=n_directions, eval_last_k_tokens=16, seed=seed,
        )
        results_by_dtype[dt] = {
            "revision": rev,
            "sub_ulp_sweep": sub_res,
            "compression_scale_sweep": comp_res,
        }
        l0_sub = sub_res["per_layer"][f"layer_{probe_layers[0]}"]
        l0_cmp = comp_res["per_layer"][f"layer_{probe_layers[0]}"]
        print(
            f"  dtype={dt:8s} rep_clean_max={sub_res['repeated_clean_control']['logit_linf_max']:.2e} "
            f"L0_zero_ctrl={l0_sub['zero_perturbation_control']['logit_linf_max']:.2e} "
            f"L0_sub_eps0.001={l0_sub['eps_sweep'][0]['logit_linf_mean']:.5f} "
            f"L0_comp_slope={l0_cmp['empirical_w_linf']:.4f} (R2={l0_cmp['linearity_r2']}, int={l0_cmp['ulp_intercept_linf']:.4f})"
        )
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "max_length": max_length,
        "device": device,
        "dtypes_tested": dtypes,
        "n_directions": n_directions,
        "by_dtype": results_by_dtype,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pass 2 Section A: Retrieval & Numerical Sensitivity Confound Audit.")
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--revision", type=str, default="")
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--sens-max-length", type=int, default=256)
    ap.add_argument("--n-per-category", type=int, default=1)
    ap.add_argument("--dtypes", type=str, nargs="+", default=["bfloat16", "float32"])
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--n-directions", type=int, default=6)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ret-dtype", type=str, default="bfloat16" if torch.cuda.is_available() else "float32")
    ap.add_argument("--skip-retrieval", action="store_true")
    ap.add_argument("--skip-sensitivity", action="store_true")
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--out", type=str, default="output/pass2/confound_audit.json")
    args = ap.parse_args()

    rev = args.revision or PINNED_MODELS.get(args.model, {}).get("revision")
    payload: dict[str, Any] = {"model_id": args.model, "seed": args.seed, "device": args.device}
    if not args.skip_retrieval:
        print("=== Pass 2 Audit A1: Patched Retrieval EM & QA F1 ===")
        payload["retrieval_audit"] = run_retrieval_audit(
            args.model, rev, args.max_length, args.n_per_category, args.device, args.ret_dtype, args.seed
        )
    if not args.skip_sensitivity:
        print("\n=== Pass 2 Audit A2: Precision-Isolated Layer Sensitivity ===")
        payload["sensitivity_audit"] = run_precision_sensitivity_audit(
            args.model, rev, args.sens_max_length,
            args.dtypes, args.layers, args.n_directions, args.device, args.seed
        )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved Pass 2 confound audit to {out_p}")


if __name__ == "__main__":
    main()
