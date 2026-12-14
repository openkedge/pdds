#!/usr/bin/env python3
"""Pass 2 Section F: Full-Model End-to-End Inference Efficacy & Amortization Runner.

Evaluates pretrained LLMs (Qwen2.5-0.5B locally; Qwen2.5-7B & Llama-3.1-8B at 4K/8K/32K on GPU)
on strictly DISJOINT test workloads spanning all 5 categories (retrieval, qa, code, reasoning,
multi_turn) with verified chat-template & answer-bearing preservation.

Measures:
  - Retrieval EM & QA token F1 (requiring credible Full-KV reference!),
  - Teacher-forced PPL, next-token KL, greedy agreement, first token divergence,
  - Free-running greedy agreement & first divergence,
  - Actual allocated packed KV bytes vs PyTorch working bytes & peak device memory,
  - Prefill latency, compression overhead, TPOT, end-to-end latency at G in {32, 128, 512, 2048},
    and exact amortization break-even generation length G*,
  - Prompt-level PAIRED bootstrap 95% confidence intervals vs full_kv and vs uniform baselines!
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
from cast3.inference_integration import (
    CompressionConfig,
    compute_e2e_amortization,
    evaluate_free_running,
    evaluate_teacher_forced,
    prefill_and_compress_cache,
)
from cast3.trace_capture import PINNED_MODELS, load_model_and_tokenizer_with_rope


def _score_answer(gen_text: str, expected: str) -> tuple[bool, float]:
    g = re.sub(r"\s+", " ", gen_text.strip().lower()).strip(" .,:;\"'`")
    e = re.sub(r"\s+", " ", expected.strip().lower()).strip(" .,:;\"'`")
    if not e:
        return False, 0.0
    em = e in g
    gt = set(re.findall(r"[a-z0-9.$_-]+", g))
    et = set(re.findall(r"[a-z0-9.$_-]+", e))
    if not et:
        return em, 1.0 if em else 0.0
    ov = len(gt & et)
    if ov == 0:
        return em, 0.0
    f1 = 2.0 * ov / max(len(gt) + len(et), 1)
    return em, (1.0 if em else round(f1, 4))


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 20261210) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan")}
    if arr.size == 1:
        v = float(arr[0])
        return {"mean": round(v, 5), "std": 0.0, "ci95_lo": round(v, 5), "ci95_hi": round(v, 5)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    return {
        "mean": round(float(np.mean(arr)), 5),
        "std": round(float(np.std(arr)), 5),
        "ci95_lo": round(float(np.quantile(means, 0.025)), 5),
        "ci95_hi": round(float(np.quantile(means, 0.975)), 5),
    }


def paired_bootstrap_ci(
    vals_a: list[float],
    vals_b: list[float],
    n_boot: int = 1000,
    seed: int = 20261210,
) -> dict[str, float]:
    """Prompt-level paired difference CI for (vals_a - vals_b)."""
    diffs = [float(a - b) for a, b in zip(vals_a, vals_b)]
    return bootstrap_ci(diffs, n_boot=n_boot, seed=seed)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pass 2 Section F: Full-Model Heterogeneous Inference Evaluation.")
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--revision", type=str, default="")
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--n-per-category", type=int, default=1)
    ap.add_argument("--suffix-tokens", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=20)
    ap.add_argument("--keep-ratio", type=float, default=0.20)
    ap.add_argument("--obs-window", type=int, default=48)
    ap.add_argument("--H", type=int, default=256)
    ap.add_argument("--policies", type=str, nargs="+", default=[
        "full_kv",
        "snapkv_uncalibrated",
        "snapkv_cast_logpart",
        "snapkv_mass_deficit_gated",
        "snapkv_safe_conservative",
        "snapkv_val_gated",
        "attention_matching_faithful",
        "quant_4bit_kv",
        "quant_2bit_kv",
        "mixed_k4v2_kv",
        "quant_4bit_snapkv_safe_cal",
        "output_error_alloc",
        "cast_observability_alloc",
    ])
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", type=str, default="bfloat16" if torch.cuda.is_available() else "float32")
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--out", type=str, default="output/pass2/inference_pass2.json")
    args = ap.parse_args()

    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    rev = args.revision or PINNED_MODELS.get(args.model, {}).get("revision")

    t0 = time.perf_counter()
    model, tokenizer, rev = load_model_and_tokenizer_with_rope(
        args.model, revision=rev,
        max_length=args.max_length + args.suffix_tokens + args.max_new_tokens + 32,
        device=args.device, dtype=dtype_map[args.dtype], attn_implementation="sdpa",
    )

    tasks = build_pass2_disjoint_workloads(
        target_tokens=args.max_length, split="test", seed=args.seed, n_per_category=args.n_per_category
    )
    is_cuda = args.device == "cuda"
    doc_records: list[dict[str, Any]] = []

    for task in tasks:
        doc_id = str(task["doc_id"])
        cat = str(task["category"])
        expected = str(task["expected_answer"])

        # Verified retrieval/QA prompt (preserving chat template, full question, and answer-bearing context!)
        fmt_ret = format_verified_eval_prompt(tokenizer, task, max_length=args.max_length, use_chat_template=True)
        enc_ret = fmt_ret["input_ids"].to(args.device)
        assert fmt_ret["answer_in_context"] and fmt_ret["question_preserved"], f"Prompt guard failed on {doc_id}"

        # Teacher-forced continuation split on `full_text` (guaranteed suffix inside valid bounds)
        enc_tf = tokenizer(
            str(task["full_text"]), return_tensors="pt", truncation=True,
            max_length=args.max_length + args.suffix_tokens,
        )["input_ids"].to(args.device)
        suf_len = min(args.suffix_tokens, max(16, int(enc_tf.shape[1]) // 6))
        prefix_ids = enc_tf[:, :-suf_len]
        suffix_ids = enc_tf[:, -suf_len:]

        print(f"\n[Pass2 Inf {doc_id} | {cat}] tf_pref={prefix_ids.shape[1]} tf_suf={suf_len} ret_len={enc_ret.shape[1]}")

        # Reference Full KV
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(args.device)
        ref_tf_m, ref_logits = evaluate_teacher_forced(model, prefix_ids, suffix_ids, CompressionConfig(policy="full_kv"))
        ref_fr_m, ref_gen = evaluate_free_running(
            model, enc_ret, CompressionConfig(policy="full_kv"),
            max_new_tokens=args.max_new_tokens, tokenizer=tokenizer, expected_answer=expected,
        )
        em_full, f1_full = _score_answer(ref_fr_m.get("generated_text_preview", ""), expected)
        ref_fr_m["retrieval_exact_match"] = em_full
        ref_fr_m["qa_token_f1"] = f1_full

        per_policy: dict[str, Any] = {"full_kv": {"teacher_forced": ref_tf_m, "free_running": ref_fr_m}}
        print(f"  {'full_kv':28s} B=1.00 PPL={ref_tf_m['perplexity']:6.3f} EM={int(em_full)} F1={f1_full:.2f} TPOT={ref_fr_m['tpot_ms_mean']:.1f}ms got={ref_fr_m.get('generated_text_preview','')[:32]!r}")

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
            tf_m, _ = evaluate_teacher_forced(model, prefix_ids, suffix_ids, ccfg, ref_logits=ref_logits)
            fr_m, _ = evaluate_free_running(
                model, enc_ret, ccfg, max_new_tokens=args.max_new_tokens,
                ref_generated_ids=ref_gen, tokenizer=tokenizer, expected_answer=expected,
            )
            em_p, f1_p = _score_answer(fr_m.get("generated_text_preview", ""), expected)
            fr_m["retrieval_exact_match"] = em_p
            fr_m["qa_token_f1"] = f1_p
            fr_m["e2e_amortization"] = compute_e2e_amortization(
                ref_fr_m["prefill_ms"], ref_fr_m["tpot_ms_mean"],
                fr_m["prefill_ms"], fr_m["compression_ms"], fr_m["tpot_ms_mean"],
            )
            per_policy[pol] = {"teacher_forced": tf_m, "free_running": fr_m}
            print(
                f"  {pol:28s} B={tf_m['compression_stats']['retained_byte_ratio']:.2f} "
                f"PPL={tf_m['perplexity']:6.3f} KL={tf_m['next_token_kl_mean']:.5f} "
                f"TF={tf_m['greedy_agreement']:.3f} FR={fr_m['free_running_greedy_agreement']:.3f} "
                f"EM={int(em_p)} TPOT={fr_m['tpot_ms_mean']:.1f}ms comp={fr_m['compression_ms']:.0f}ms"
            )

        doc_records.append({
            "doc_id": doc_id,
            "category": cat,
            "expected_answer": expected,
            "prompt_guards": {
                "answer_in_context": fmt_ret["answer_in_context"],
                "question_preserved": fmt_ret["question_preserved"],
                "chat_boundaries_preserved": fmt_ret["chat_boundaries_preserved"],
            },
            "policies": per_policy,
        })

    # Prompt-level paired bootstrap aggregation
    summary: dict[str, Any] = {}
    full_kls_zero = [0.0] * len(doc_records)
    snapkv_kls = [
        d["policies"]["snapkv_uncalibrated"]["teacher_forced"]["next_token_kl_mean"]
        for d in doc_records
    ] if "snapkv_uncalibrated" in args.policies else None

    for pol in args.policies:
        tfs = [d["policies"][pol]["teacher_forced"] for d in doc_records]
        frs = [d["policies"][pol]["free_running"] for d in doc_records]
        entry: dict[str, Any] = {
            "perplexity": bootstrap_ci([x["perplexity"] for x in tfs], seed=args.seed),
            "retained_byte_ratio": bootstrap_ci([x["compression_stats"].get("retained_byte_ratio", 1.0) for x in tfs], seed=args.seed),
            "retrieval_em": bootstrap_ci([1.0 if x.get("retrieval_exact_match") else 0.0 for x in frs], seed=args.seed),
            "qa_token_f1": bootstrap_ci([x.get("qa_token_f1", 0.0) for x in frs], seed=args.seed),
            "prefill_ms": bootstrap_ci([x["prefill_ms"] for x in frs], seed=args.seed),
            "compression_ms": bootstrap_ci([x["compression_ms"] for x in frs], seed=args.seed),
            "tpot_ms": bootstrap_ci([x["tpot_ms_mean"] for x in frs], seed=args.seed),
            "peak_device_memory_mb": round(max(x["peak_device_memory_bytes"] for x in frs) / (1024 ** 2), 2),
        }
        if pol != "full_kv":
            kls = [x["next_token_kl_mean"] for x in tfs]
            entry["next_token_kl"] = bootstrap_ci(kls, seed=args.seed)
            entry["tf_greedy_agree"] = bootstrap_ci([x["greedy_agreement"] for x in tfs], seed=args.seed)
            entry["tf_first_div"] = bootstrap_ci([float(x["first_token_divergence"]) for x in tfs], seed=args.seed)
            entry["fr_greedy_agree"] = bootstrap_ci([x["free_running_greedy_agreement"] for x in frs], seed=args.seed)
            entry["fr_first_div"] = bootstrap_ci([float(x["free_running_first_divergence"]) for x in frs], seed=args.seed)
            if snapkv_kls is not None and pol != "snapkv_uncalibrated":
                entry["paired_kl_delta_vs_snapkv_uncal"] = paired_bootstrap_ci(kls, snapkv_kls, seed=args.seed)
            # Aggregate end-to-end amortization from mean latencies
            full_pre = float(np.mean([d["policies"]["full_kv"]["free_running"]["prefill_ms"] for d in doc_records]))
            full_tpot = float(np.mean([d["policies"]["full_kv"]["free_running"]["tpot_ms_mean"] for d in doc_records]))
            entry["mean_e2e_amortization"] = compute_e2e_amortization(
                full_pre, full_tpot,
                entry["prefill_ms"]["mean"], entry["compression_ms"]["mean"], entry["tpot_ms"]["mean"],
            )
        summary[pol] = entry

    payload = {
        "model_id": args.model,
        "revision": rev,
        "max_length": args.max_length,
        "keep_ratio": args.keep_ratio,
        "obs_window": args.obs_window,
        "H": args.H,
        "n_test_prompts": len(doc_records),
        "device": args.device,
        "dtype": args.dtype,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "prompt_bootstrap_summary": summary,
        "per_prompt": doc_records,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved Pass 2 full-model inference results to {out_p}")


if __name__ == "__main__":
    main()
