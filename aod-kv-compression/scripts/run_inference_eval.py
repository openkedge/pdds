#!/usr/bin/env python3
"""Workstream G Runner: Full-Model Weighted-KV Inference Evaluation for CAST-Calibrate.

Evaluates:
  1. Attention replay (frozen future queries & suffixes via captured LayerTrace),
  2. Teacher-forced generation with matched suffix tokens (PPL, next-token KL, greedy agreement, first divergence),
  3. Free-running autoregressive generation (greedy agreement, first divergence, retrieval exact match,
     QA F1, retained KV bytes, peak device memory, TPOT, compression overhead).

Usage:
  # Instant CPU self-test (dummy 2-layer Qwen2 model, <1s):
  python3 scripts/run_inference_eval.py --self-test

  # Pretrained model on GPU work machine (e.g., Qwen2.5-7B-Instruct at 4K or 8K):
  python3 scripts/run_inference_eval.py --model Qwen/Qwen2.5-7B-Instruct --max-length 4096 \\
      --keep-ratio 0.20 --device cuda --dtype bfloat16 --out output/inference/qwen7b_4k_eval.json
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cast3.eval_corpus import build_verifiable_long_context_suite
from cast3.inference_integration import (
    CompressionConfig,
    evaluate_free_running,
    evaluate_teacher_forced,
    prefill_and_compress_cache,
    run_inference_self_test,
)
from cast3.trace_capture import PINNED_MODELS, load_model_and_tokenizer_with_rope


def document_bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 20261207) -> dict[str, float]:
    """Document-level nonparametric bootstrap mean and 95% CI (never treats correlated tokens as i.i.d.!)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan")}
    if arr.size == 1:
        v = float(arr[0])
        return {"mean": v, "ci95_lo": v, "ci95_hi": v}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    return {
        "mean": round(float(np.mean(arr)), 5),
        "std": round(float(np.std(arr)), 5),
        "ci95_lo": round(float(np.quantile(means, 0.025)), 5),
        "ci95_hi": round(float(np.quantile(means, 0.975)), 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Workstream G: Full-Model CAST-Calibrate Inference Evaluation.")
    ap.add_argument("--self-test", action="store_true", help="Run fast dummy-model parity & integration self-test.")
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--revision", type=str, default="")
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--suffix-tokens", type=int, default=128)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--keep-ratio", type=float, default=0.20)
    ap.add_argument("--obs-window", type=int, default=64)
    ap.add_argument("--H", type=int, default=256)
    ap.add_argument("--policies", type=str, nargs="+", default=[
        "full_kv",
        "evict_uncalibrated",
        "evict_uniform",
        "evict_cast_logpart",
        "evict_cast_thompson",
        "evict_cast_dH",
        "snapkv_uncalibrated",
        "snapkv_cast_dH",
        "attention_matching",
        "attention_matching_cast_dH",
    ])
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", type=str, default="bfloat16" if torch.cuda.is_available() else "float32",
                    choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--rope-scaling", type=str, default="auto", choices=["auto", "native", "yarn"])
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--out", type=str, default="output/inference/inference_eval.json")
    args = ap.parse_args()

    if args.self_test:
        res = run_inference_self_test()
        print(json.dumps(res, indent=2))
        return

    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    revision = args.revision or PINNED_MODELS.get(args.model, {}).get("revision")

    t0 = time.perf_counter()
    model, tokenizer, revision = load_model_and_tokenizer_with_rope(
        args.model,
        revision=revision,
        max_length=args.max_length + args.suffix_tokens + args.max_new_tokens,
        device=args.device,
        dtype=dtype_map[args.dtype],
        attn_implementation="sdpa",
        rope_scaling_mode=args.rope_scaling,
    )

    suite = build_verifiable_long_context_suite(target_tokens=args.max_length, seed=args.seed)
    doc_records: list[dict[str, Any]] = []

    for task in suite:
        doc_id = str(task["doc_id"])
        expected_ans = str(task.get("primary_expected_continuation", "")).strip()
        enc_full = tokenizer(
            str(task["full_text"]),
            return_tensors="pt",
            truncation=True,
            max_length=args.max_length + args.suffix_tokens,
        )["input_ids"].to(args.device)

        total_len = int(enc_full.shape[1])
        suf_len = min(args.suffix_tokens, max(16, total_len // 6))
        pref_len = total_len - suf_len
        prefix_ids = enc_full[:, :pref_len]
        suffix_ids = enc_full[:, pref_len:]

        # Prepare exact retrieval prompt preserving the trailing `query_suffix` (never truncating it off!)
        q_suf_ids = tokenizer(
            "\n" + str(task["query_suffix"]),
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"].to(args.device)
        max_ctx_len = max(64, args.max_length - int(q_suf_ids.shape[1]))
        ctx_ids = tokenizer(
            str(task["context"]),
            return_tensors="pt",
            truncation=True,
            max_length=max_ctx_len,
        )["input_ids"].to(args.device)
        enc_ret = torch.cat([ctx_ids, q_suf_ids], dim=1)

        same_prompt = bool(prefix_ids.shape == enc_ret.shape and torch.equal(prefix_ids, enc_ret))
        is_cuda = args.device == "cuda"

        print(f"\n[Doc: {doc_id}] prefix={pref_len}, tf_suffix={suf_len}, ret_prompt={enc_ret.shape[1]}")
        if same_prompt:
            if is_cuda:
                torch.cuda.reset_peak_memory_stats(args.device)
            full_pre = prefill_and_compress_cache(model, prefix_ids, CompressionConfig(policy="full_kv"))
            full_peak = int(torch.cuda.max_memory_allocated(args.device)) if is_cuda else 0
            ref_tf_m, ref_logits = evaluate_teacher_forced(
                model, prefix_ids, suffix_ids, CompressionConfig(policy="full_kv"), precomputed=full_pre
            )
            ref_fr_m, ref_gen = evaluate_free_running(
                model, enc_ret, CompressionConfig(policy="full_kv"),
                max_new_tokens=args.max_new_tokens, tokenizer=tokenizer, expected_answer=expected_ans,
                precomputed=full_pre, prefill_peak_mem_bytes=full_peak,
            )
            del full_pre
            if is_cuda:
                torch.cuda.empty_cache()
        else:
            ref_tf_m, ref_logits = evaluate_teacher_forced(
                model, prefix_ids, suffix_ids, CompressionConfig(policy="full_kv")
            )
            ref_fr_m, ref_gen = evaluate_free_running(
                model, enc_ret, CompressionConfig(policy="full_kv"),
                max_new_tokens=args.max_new_tokens, tokenizer=tokenizer, expected_answer=expected_ans,
            )

        per_policy: dict[str, Any] = {
            "full_kv": {"teacher_forced": ref_tf_m, "free_running": ref_fr_m}
        }
        for pol in args.policies:
            if pol == "full_kv":
                continue
            ccfg = CompressionConfig(
                policy=pol,  # type: ignore[arg-type]
                keep_ratio=args.keep_ratio,
                obs_window=args.obs_window,
                horizon_H=args.H,
                seed=args.seed,
            )
            if same_prompt:
                if is_cuda:
                    torch.cuda.reset_peak_memory_stats(args.device)
                pol_pre = prefill_and_compress_cache(model, prefix_ids, ccfg)
                pol_peak = int(torch.cuda.max_memory_allocated(args.device)) if is_cuda else 0
                tf_m, _ = evaluate_teacher_forced(
                    model, prefix_ids, suffix_ids, ccfg, ref_logits=ref_logits, precomputed=pol_pre
                )
                fr_m, _ = evaluate_free_running(
                    model, enc_ret, ccfg, max_new_tokens=args.max_new_tokens,
                    ref_generated_ids=ref_gen, tokenizer=tokenizer, expected_answer=expected_ans,
                    precomputed=pol_pre, prefill_peak_mem_bytes=pol_peak,
                )
                del pol_pre
                if is_cuda:
                    torch.cuda.empty_cache()
            else:
                tf_m, _ = evaluate_teacher_forced(model, prefix_ids, suffix_ids, ccfg, ref_logits=ref_logits)
                fr_m, _ = evaluate_free_running(
                    model, enc_ret, ccfg, max_new_tokens=args.max_new_tokens,
                    ref_generated_ids=ref_gen, tokenizer=tokenizer, expected_answer=expected_ans,
                )
            per_policy[pol] = {"teacher_forced": tf_m, "free_running": fr_m}
            print(
                f"  {pol:26s} bytes={tf_m['compression_stats']['retained_byte_ratio']:.2f} "
                f"PPL={tf_m['perplexity']:7.3f} KL={tf_m['next_token_kl_mean']:.5f} "
                f"TF_agree={tf_m['greedy_agreement']:.3f} FR_agree={fr_m['free_running_greedy_agreement']:.3f} "
                f"ret_EM={fr_m.get('retrieval_exact_match')} TPOT={fr_m['tpot_ms_mean']:.1f}ms"
            )

        doc_records.append({
            "doc_id": doc_id,
            "prefix_len": pref_len,
            "suffix_len": suf_len,
            "expected_answer": expected_ans,
            "policies": per_policy,
        })

    # Document-level bootstrap aggregation (never treating correlated tokens as independent!)
    summary: dict[str, Any] = {}
    for pol in args.policies:
        tfs = [d["policies"][pol]["teacher_forced"] for d in doc_records]
        frs = [d["policies"][pol]["free_running"] for d in doc_records]
        entry: dict[str, Any] = {
            "perplexity": document_bootstrap_ci([x["perplexity"] for x in tfs], seed=args.seed),
            "retained_byte_ratio": document_bootstrap_ci(
                [x["compression_stats"].get("retained_byte_ratio", 1.0) for x in tfs], seed=args.seed
            ),
            "tpot_ms": document_bootstrap_ci([x["tpot_ms_mean"] for x in frs], seed=args.seed),
            "compression_ms": document_bootstrap_ci([x["compression_ms"] for x in frs], seed=args.seed),
            "retrieval_exact_match": document_bootstrap_ci(
                [1.0 if x.get("retrieval_exact_match") else 0.0 for x in frs], seed=args.seed
            ),
            "qa_token_f1": document_bootstrap_ci([x.get("qa_token_f1", 0.0) for x in frs], seed=args.seed),
            "peak_device_memory_mb": round(max(x["peak_device_memory_bytes"] for x in frs) / (1024 ** 2), 2),
        }
        if pol != "full_kv":
            entry["next_token_kl_mean"] = document_bootstrap_ci([x["next_token_kl_mean"] for x in tfs], seed=args.seed)
            entry["tf_greedy_agreement"] = document_bootstrap_ci([x["greedy_agreement"] for x in tfs], seed=args.seed)
            entry["tf_first_divergence"] = document_bootstrap_ci([float(x["first_token_divergence"]) for x in tfs], seed=args.seed)
            entry["fr_greedy_agreement"] = document_bootstrap_ci([x["free_running_greedy_agreement"] for x in frs], seed=args.seed)
            entry["fr_first_divergence"] = document_bootstrap_ci([float(x["free_running_first_divergence"]) for x in frs], seed=args.seed)
        summary[pol] = entry

    payload = {
        "model_id": args.model,
        "revision": revision,
        "max_length": args.max_length,
        "keep_ratio": args.keep_ratio,
        "obs_window": args.obs_window,
        "H": args.H,
        "device": args.device,
        "dtype": args.dtype,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "document_bootstrap_summary": summary,
        "per_document": doc_records,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved full-model inference evaluation to {out_p}")


if __name__ == "__main__":
    main()
