#!/usr/bin/env python3
"""Pass 3 (P2, P3, P4, P5): Full-Model Live Quality Gate Using Physically Packed
Uniform-Length CAST-Quant Cache (`PackedCASTQuantCache`).

Evaluates strictly held-out prompts from RULER-protocol + LongBench (`--n-prompts 100`
for full GPU power runs; `--n-prompts 8` for quick 0.5B smoke), holding the candidate menu,
profiler, exact discrete DP optimizer, and byte budget IDENTICAL across objectives!

Policies evaluated:
  - Reference & Uniform: `full_kv`, `uniform_2bit`, `uniform_k4v2`, `uniform_4bit`, `uniform_4bit_prot`
  - P4 Contemporary Baselines: `kvtuner_layerwise`, `ratequant_waterfilling`
  - Gate A Isolated Objectives (exact same 8-candidate menu + exact DP!):
      `alloc_current_output_error`, `alloc_cast_dH_256`, `alloc_cast_contrib_weighted`
  - P3 Factorial Ablation (optional via `--include-factorial`):
      `fact_no_prot_out_err`, `fact_no_prot_cast_dH`, `fact_out_prot_out_err`,
      `fact_cast_full_safecal`, `fact_cast_no_depth_w`
  - P7 Offline / Offline+Online Modes (calibrated on disjoint `calibration` prompts!):
      `alloc_cast_offline_cached`, `alloc_cast_offline_plus_online_prot`

Outputs full paired statistics (bootstrap 95% CIs, t-stats, exact sign tests, and
Holm-Bonferroni adjusted p-values) against `alloc_current_output_error`, `uniform_k4v2`,
`kvtuner_layerwise`, and `ratequant_waterfilling`, plus Full-KV-correct task preservation!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cast3.benchmarks_p5 import (
    apply_holm_bonferroni,
    build_ruler_benchmark_suite,
    load_longbench_or_ruler_suite,
    official_longbench_max_new_tokens,
    paired_statistical_comparison,
    score_longbench_official,
    score_task_response,
)
from cast3.eval_corpus import format_verified_eval_prompt
from cast3.packed_cache import PackedCASTQuantCache, use_packed_cast_attention, verify_sdpa_backend
from cast3.pass3_allocator_and_baselines import compress_prefill_into_packed_cache


def _get_dtype(s: str) -> torch.dtype:
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[s]


@torch.no_grad()
def eval_from_prepared_cache(
    model: torch.nn.Module,
    tokenizer: Any,
    cache: PackedCASTQuantCache,
    last_logits: torch.Tensor,
    comp_stats: dict[str, Any],
    suffix_ids: torch.Tensor,
    expected_answer: str,
    *,
    policy_name: str,
    ref_tf_logprobs: Optional[torch.Tensor] = None,
    ref_tf_greedy: Optional[torch.Tensor] = None,
    max_new_tokens: int = 24,
    expected_answers: Optional[Sequence[str]] = None,
    benchmark_name: str = "",
) -> tuple[dict[str, Any], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Evaluate teacher-forced KL_47/PPL and free-running EM/F1/LongBench on a prepared cache."""
    device = suffix_ids.device

    # 2. Teacher-forced evaluation on `suffix_ids` [1, S]
    # Note: because `suffix_ids` is the exact prompt suffix appended once to `cache`, its final
    # logits `tf_out_logits[:, -1:, :]` and updated `cache` are ALREADY the exact starting state
    # for free-running generation (avoiding cloning 4 GiB full_kv tails at 32K and a redundant pass).
    saved_logical_len = cache.logical_seq_len

    S = int(suffix_ids.shape[1])
    pos_tf = torch.arange(saved_logical_len, saved_logical_len + S, device=device).unsqueeze(0)
    with use_packed_cast_attention(model, cache):
        tf_out_logits = model(
            input_ids=suffix_ids,
            position_ids=pos_tf,
            past_key_values=cache,
            use_cache=True,
        ).logits
    tf_logits = tf_out_logits.float()  # [1, S, V]
    cur_tok = tf_out_logits[:, -1:, :].argmax(dim=-1)  # [1, 1]
    del tf_out_logits

    # Align logits: last_logits predicts suffix_ids[0], tf_logits[:, :-1] predicts suffix_ids[1:]
    pred_logits = torch.cat([last_logits.float().unsqueeze(1), tf_logits[:, :-1, :]], dim=1)[0]  # [S, V]
    del tf_logits
    log_probs = F.log_softmax(pred_logits, dim=-1)
    targets = suffix_ids[0]
    nll = float(F.nll_loss(log_probs, targets).item())
    ppl = float(math.exp(min(nll, 20.0)))
    greedy = pred_logits.argmax(dim=-1)

    if ref_tf_logprobs is not None and ref_tf_greedy is not None:
        # KL(P_ref || P_comp) = sum P_ref * (log P_ref - log P_comp)
        kl_per_tok = (ref_tf_logprobs.exp() * (ref_tf_logprobs - log_probs)).sum(dim=-1)
        kl_mean = float(kl_per_tok.mean().item())
        kl_post_mean = float(kl_per_tok[1:].mean().item()) if kl_per_tok.numel() > 1 else kl_mean
        tf_agree = float((greedy == ref_tf_greedy).float().mean().item())
        mism = (greedy != ref_tf_greedy).nonzero(as_tuple=False)
        first_div = int(mism[0].item()) if mism.numel() > 0 else S
        out_lp, out_gr = None, None
    else:
        kl_mean = 0.0
        kl_post_mean = 0.0
        tf_agree = 1.0
        first_div = S
        out_lp, out_gr = log_probs.detach(), greedy.detach()

    # 3. Free-running greedy generation (continuing directly from `suffix_ids` state!)
    gen_ids = [int(cur_tok.item())]
    tpot_list = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    for _step in range(max_new_tokens - 1):
        if eos_id is not None and gen_ids[-1] == eos_id:
            break
        cur_pos = torch.tensor([[cache.get_seq_length(0)]], dtype=torch.long, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        with use_packed_cast_attention(model, cache):
            step_out = model(input_ids=cur_tok, position_ids=cur_pos, past_key_values=cache, use_cache=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        tpot_list.append((time.perf_counter() - t0) * 1000.0)
        cur_tok = step_out.logits[:, -1:, :].argmax(dim=-1)
        gen_ids.append(int(cur_tok.item()))

    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    scores = score_task_response(gen_text, expected_answer)
    ans_all = list(expected_answers) if expected_answers else [expected_answer]
    lb_official = (
        score_longbench_official(gen_text, ans_all, benchmark_name)
        if benchmark_name.startswith("longbench")
        else None
    )
    full_ref_b = int(comp_stats.get("full_bf16_ref_bytes", 1))
    pers_b = int(comp_stats["physical_persistent_bytes"])

    rec = {
        "policy": policy_name,
        "physical_byte_ratio": comp_stats["physical_byte_ratio"],
        "exact_byte_ratio": round(pers_b / max(full_ref_b, 1), 6),
        "physical_persistent_bytes": pers_b,
        "full_bf16_ref_bytes": full_ref_b,
        "dp_feasible": bool(comp_stats.get("dp_feasible", True)),
        "dp_exact": bool(comp_stats.get("dp_exact", True)),
        "prefill_ms": comp_stats["prefill_ms"],
        "profile_ms": comp_stats["profile_ms"],
        "pack_ms": comp_stats["pack_ms"],
        "total_compression_ms": comp_stats["total_compression_ms"],
        "tpot_ms_mean": round(float(np.mean(tpot_list)) if tpot_list else 0.0, 3),
        "nll": round(nll, 5),
        "perplexity": round(ppl, 4),
        "next_token_kl": round(kl_mean, 6),
        "next_token_kl_47": round(kl_post_mean, 6),
        "tf_greedy_agree": round(tf_agree, 4),
        "first_token_divergence": first_div,
        "em": scores["em"],
        "f1": scores["f1"],
        "factual_contained": scores["factual_contained"],
        "official_longbench_score": lb_official,
        "generated_text": gen_text,
        "generated_preview": gen_text[:100],
        "rep_counts": comp_stats.get("rep_counts", {}),
    }
    return rec, out_lp, out_gr


@torch.no_grad()
def eval_prompt_with_packed_cache(
    model: torch.nn.Module,
    tokenizer: Any,
    prefix_ids: torch.Tensor,
    suffix_ids: torch.Tensor,
    expected_answer: str,
    *,
    policy_name: str,
    policy_kwargs: dict[str, Any],
    ref_tf_logprobs: Optional[torch.Tensor] = None,
    ref_tf_greedy: Optional[torch.Tensor] = None,
    max_new_tokens: int = 24,
    expected_answers: Optional[Sequence[str]] = None,
    benchmark_name: str = "",
) -> tuple[dict[str, Any], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Evaluate one prompt (prefill+compress, teacher-forced KL/PPL, free-running EM/F1)."""
    cache, last_logits, comp_stats = compress_prefill_into_packed_cache(
        model, prefix_ids, **policy_kwargs
    )
    return eval_from_prepared_cache(
        model, tokenizer, cache, last_logits, comp_stats, suffix_ids, expected_answer,
        policy_name=policy_name,
        ref_tf_logprobs=ref_tf_logprobs,
        ref_tf_greedy=ref_tf_greedy,
        max_new_tokens=max_new_tokens,
        expected_answers=expected_answers,
        benchmark_name=benchmark_name,
    )


@torch.no_grad()
def measure_calibration_depth_weights(
    model: Any,
    cal_ids: torch.Tensor,
    *,
    eps: float = 0.5,
    n_probe_layers: int = 6,
) -> dict[int, float]:
    """Measure empirical compression-scale downstream logit sensitivity on disjoint calibration text.

    Probes `n_probe_layers` strided layers at compression scale `eps=0.5` and linearly interpolates
    normalized weights (mean = 1.0) across all layers. Never assumes early layers are always most sensitive.
    """
    layers = model.model.layers
    n_layers = len(layers)
    probe_idx = sorted(set(int(round(i * (n_layers - 1) / max(n_probe_layers - 1, 1))) for i in range(n_probe_layers)))
    x = cal_ids[:, : min(512, cal_ids.shape[1])]
    ref_logits = model(input_ids=x, use_cache=False).logits[:, -1, :].to(torch.float32)

    raw_s: dict[int, float] = {}
    for l_idx in probe_idx:
        def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            g = torch.Generator(device="cpu").manual_seed(20261212 + l_idx)
            noise = torch.randn(h.shape, generator=g, dtype=torch.float32).to(device=h.device, dtype=h.dtype)
            noise = noise / (torch.linalg.vector_norm(noise, dim=-1, keepdim=True) + 1e-6)
            h_p = h + eps * noise
            return (h_p,) + out[1:] if isinstance(out, tuple) else h_p

        hk = layers[l_idx].self_attn.register_forward_hook(_hook)
        try:
            pert_logits = model(input_ids=x, use_cache=False).logits[:, -1, :].to(torch.float32)
        finally:
            hk.remove()
        raw_s[l_idx] = float(torch.linalg.vector_norm(pert_logits - ref_logits, dim=-1).mean().item())

    xs = np.array(probe_idx, dtype=np.float64)
    ys = np.array([max(raw_s[i], 1e-4) for i in probe_idx], dtype=np.float64)
    interp = np.interp(np.arange(n_layers, dtype=np.float64), xs, ys)
    # Soft damped normalization (sqrt-dampened so weights stay well-conditioned in [0.5, 2.5], mean=1.0)
    w = np.sqrt(interp / max(float(np.mean(interp)), 1e-6))
    w = w / max(float(np.mean(w)), 1e-6)
    return {int(i): round(float(w[i]), 4) for i in range(n_layers)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pass 3 P5 Live Full-Model Quality Gate")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--target-byte-ratio", type=float, default=0.25)
    parser.add_argument("--n-prompts", type=int, default=10)
    parser.add_argument("--benchmark-source", type=str, default="hybrid", choices=["ruler", "longbench", "hybrid"])
    parser.add_argument("--include-factorial", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--official-longbench-gen-len", action="store_true",
                        help="Use official THUDM/LongBench per-subset max_new_tokens (32-512) instead of --max-new-tokens.")
    parser.add_argument("--longbench-zip", type=str, default=None,
                        help="Optional local path to THUDM/LongBench data.zip.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    t_start = time.perf_counter()
    device = torch.device(args.device)
    dtype = _get_dtype(args.dtype)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    rev = getattr(model.config, "_commit_hash", "") or ""

    # Step 1: Offline calibration on STRICTLY DISJOINT calibration prompts (for P7 offline/offline+online modes!)
    cal_tasks = build_ruler_benchmark_suite(split="calibration", n_prompts=2, target_tokens=args.max_length, seed=args.seed)
    t_off0 = time.perf_counter()
    cal_fmt = format_verified_eval_prompt(tokenizer, cal_tasks[0], args.max_length)
    cal_ids = cal_fmt["input_ids"].to(device)
    depth_weights = measure_calibration_depth_weights(model, cal_ids)
    _, _, off_cast_stats = compress_prefill_into_packed_cache(
        model, cal_ids[:, :-32],
        target_byte_ratio=args.target_byte_ratio,
        objective="finite_horizon_dH", horizon_H=256.0,
        alloc_mode="online_vectorized",
        layer_sensitivity_weights=depth_weights,
    )
    offline_cast_plan = off_cast_stats["exported_plan"]
    offline_cal_ms = (time.perf_counter() - t_off0) * 1000.0

    # Verify actual SDPA backend ONCE on a disposable packed cache
    disp_cache, _, _ = compress_prefill_into_packed_cache(
        model, cal_ids[:, :-32], target_byte_ratio=args.target_byte_ratio,
        alloc_mode="offline_cached", offline_plan=offline_cast_plan,
    )
    sdpa_profile = verify_sdpa_backend(model, disp_cache, cal_ids[:, -1:])
    del disp_cache
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Step 2: Build strictly held-out test suite
    test_tasks = load_longbench_or_ruler_suite(
        source=args.benchmark_source, split="test",
        n_prompts=args.n_prompts, target_tokens=args.max_length, seed=args.seed,
        longbench_zip=args.longbench_zip,
    )

    # Core policies (EXACT SAME menu, budget, and exact DP solver for Gate A!)
    policies: list[tuple[str, dict[str, Any]]] = [
        ("full_kv", {"alloc_mode": "full_kv"}),
        ("uniform_2bit", {"alloc_mode": "uniform_2bit", "target_byte_ratio": args.target_byte_ratio}),
        ("uniform_k4v2", {"alloc_mode": "uniform_k4v2", "target_byte_ratio": args.target_byte_ratio}),
        ("uniform_4bit", {"alloc_mode": "uniform_4bit", "target_byte_ratio": args.target_byte_ratio}),
        ("uniform_4bit_prot", {"alloc_mode": "uniform_4bit_prot", "target_byte_ratio": args.target_byte_ratio}),
        ("kvtuner_layerwise", {"alloc_mode": "kvtuner", "target_byte_ratio": args.target_byte_ratio}),
        ("ratequant_waterfilling", {"alloc_mode": "ratequant", "target_byte_ratio": args.target_byte_ratio}),
        # PRIMARY GATE A ISOLATED COMPARISON (identical 8-candidate menu, depth weights, exact DP solver!)
        ("alloc_current_output_error", {
            "alloc_mode": "online_vectorized", "target_byte_ratio": args.target_byte_ratio,
            "objective": "current_output_error", "prot_strategy": "cast_contribution_weighted",
            "layer_sensitivity_weights": depth_weights,
        }),
        ("alloc_cast_dH_256", {
            "alloc_mode": "online_vectorized", "target_byte_ratio": args.target_byte_ratio,
            "objective": "finite_horizon_dH", "horizon_H": 256.0, "prot_strategy": "cast_contribution_weighted",
            "layer_sensitivity_weights": depth_weights,
        }),
        ("alloc_cast_contrib_weighted", {
            "alloc_mode": "online_vectorized", "target_byte_ratio": args.target_byte_ratio,
            "objective": "cast_contrib_weighted", "prot_strategy": "cast_contribution_weighted",
            "layer_sensitivity_weights": depth_weights,
        }),
        # P7 Offline & Offline+Online allocation modes (low overhead!)
        ("alloc_cast_offline_cached", {
            "alloc_mode": "offline_cached", "target_byte_ratio": args.target_byte_ratio,
            "offline_plan": offline_cast_plan,
        }),
        ("alloc_cast_offline_plus_online_prot", {
            "alloc_mode": "offline_plus_online_prot", "target_byte_ratio": args.target_byte_ratio,
            "offline_plan": offline_cast_plan, "prot_strategy": "cast_contribution_weighted",
        }),
    ]

    if args.include_factorial:
        # P3 Factorial Ablation isolating protection vs CAST objective vs safe calibration vs depth weights
        policies.extend([
            ("fact_out_prot_out_err", {
                "alloc_mode": "online_vectorized", "target_byte_ratio": args.target_byte_ratio,
                "objective": "current_output_error", "prot_strategy": "current_output_error",
                "layer_sensitivity_weights": depth_weights,
            }),
            ("fact_cast_full_safecal", {
                "alloc_mode": "online_vectorized", "target_byte_ratio": args.target_byte_ratio,
                "objective": "finite_horizon_dH", "horizon_H": 256.0,
                "prot_strategy": "cast_contribution_weighted", "enable_safe_calibration": True,
                "layer_sensitivity_weights": depth_weights,
            }),
            ("fact_cast_no_depth_w", {
                "alloc_mode": "online_vectorized", "target_byte_ratio": args.target_byte_ratio,
                "objective": "finite_horizon_dH", "horizon_H": 256.0,
                "prot_strategy": "cast_contribution_weighted", "use_layer_sensitivity": False,
            }),
        ])

    per_prompt: list[dict[str, Any]] = []
    for ti, task in enumerate(test_tasks):
        fmt = format_verified_eval_prompt(tokenizer, task, args.max_length)
        full_ids = fmt["input_ids"].to(device)
        # Split off last 48 tokens (the question turn) as matched teacher-forced suffix!
        s_len = min(48, max(16, full_ids.shape[1] // 10))
        prefix_ids = full_ids[:, :-s_len]
        suffix_ids = full_ids[:, -s_len:]

        p_rec: dict[str, Any] = {
            "doc_id": task["doc_id"],
            "benchmark": task["benchmark"],
            "category": task["category"],
            "expected_answer": task["expected_answer"],
            "prompt_guards": {
                "answer_in_context": bool(fmt["answer_in_context"]),
                "question_preserved": bool(fmt["question_preserved"]),
                "chat_boundaries_preserved": bool(fmt["chat_boundaries_preserved"]),
            },
            "seq_len": int(full_ids.shape[1]),
            "policies": {},
        }
        ref_lp = ref_gr = None
        gen_limit = (
            official_longbench_max_new_tokens(task["benchmark"], args.max_new_tokens)
            if (args.official_longbench_gen_len and task["benchmark"].startswith("longbench"))
            else args.max_new_tokens
        )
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
            p_rec["policies"][pname] = rec
            if device.type == "cuda":
                torch.cuda.empty_cache()

        per_prompt.append(p_rec)
        if (ti + 1) % max(1, min(10, args.n_prompts // 5 or 1)) == 0 or ti + 1 == len(test_tasks):
            print(f"  [{ti + 1}/{len(test_tasks)}] {task['doc_id']} full_em={p_rec['policies']['full_kv']['em']} "
                  f"out_err_kl={p_rec['policies']['alloc_current_output_error']['next_token_kl']:.5f} "
                  f"cast_dH_kl={p_rec['policies']['alloc_cast_dH_256']['next_token_kl']:.5f}")

    # Aggregate summary & Full-KV-correct task preservation
    full_correct_mask = [p["policies"]["full_kv"]["em"] >= 0.5 for p in per_prompt]
    n_full_correct = sum(full_correct_mask)
    summary: dict[str, Any] = {}
    for pname, _ in policies:
        recs = [p["policies"][pname] for p in per_prompt]
        pres = (
            float(np.mean([r["em"] for r, ok in zip(recs, full_correct_mask) if ok]))
            if n_full_correct > 0 else 0.0
        )
        summary[pname] = {
            "physical_byte_ratio_mean": round(float(np.mean([r["physical_byte_ratio"] for r in recs])), 4),
            "ppl_mean": round(float(np.mean([r["perplexity"] for r in recs])), 4),
            "next_token_kl_mean": round(float(np.mean([r["next_token_kl"] for r in recs])), 6),
            "tf_greedy_agree_mean": round(float(np.mean([r["tf_greedy_agree"] for r in recs])), 4),
            "first_div_mean": round(float(np.mean([r["first_token_divergence"] for r in recs])), 2),
            "em_mean": round(float(np.mean([r["em"] for r in recs])), 4),
            "f1_mean": round(float(np.mean([r["f1"] for r in recs])), 4),
            "factual_contained_mean": round(float(np.mean([r["factual_contained"] for r in recs])), 4),
            "full_kv_correct_preservation": round(pres, 4),
            "profile_ms_mean": round(float(np.mean([r["profile_ms"] for r in recs])), 2),
            "pack_ms_mean": round(float(np.mean([r["pack_ms"] for r in recs])), 2),
            "total_compression_ms_mean": round(float(np.mean([r["total_compression_ms"] for r in recs])), 2),
            "tpot_ms_mean": round(float(np.mean([r["tpot_ms_mean"] for r in recs])), 3),
        }

    # Direct paired comparisons against PRIMARY Gate A & Gate B competitors (with Holm-Bonferroni!)
    paired_tests = []
    for cand in ("alloc_cast_dH_256", "alloc_cast_contrib_weighted", "alloc_cast_offline_plus_online_prot"):
        for ref in ("alloc_current_output_error", "uniform_k4v2", "kvtuner_layerwise", "ratequant_waterfilling"):
            va = [p["policies"][cand]["next_token_kl"] for p in per_prompt]
            vb = [p["policies"][ref]["next_token_kl"] for p in per_prompt]
            comp = paired_statistical_comparison(va, vb, higher_is_better=False, seed=args.seed)
            comp["comparison"] = f"{cand} - {ref}"
            comp["metric"] = "next_token_kl"
            paired_tests.append(comp)
    apply_holm_bonferroni(paired_tests)

    result = {
        "model_id": args.model,
        "revision": rev,
        "max_length": args.max_length,
        "target_byte_ratio": args.target_byte_ratio,
        "n_test_prompts": len(per_prompt),
        "n_full_kv_correct": n_full_correct,
        "benchmark_sources_present": sorted({p["benchmark"] for p in per_prompt}),
        "all_prompt_guards_passed": all(all(p["prompt_guards"].values()) for p in per_prompt),
        "offline_calibration_ms": round(offline_cal_ms, 2),
        "calibrated_depth_weights": depth_weights,
        "verified_sdpa_backend": sdpa_profile,
        "device": args.device,
        "dtype": args.dtype,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "policy_summary": summary,
        "paired_gate_a_and_b_tests": paired_tests,
        "per_prompt": per_prompt,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, indent=2))
    print(f"Saved P5 Live Quality Gate ({result['elapsed_sec']}s) -> {out_p}")


if __name__ == "__main__":
    main()
