#!/usr/bin/env python3
"""Pass 2 Unified Frontier, Safe-Calibrate, CAST-Quant, and Observability-Allocator Runner.

Executes FOUR Pass 2 empirical suites on real pretrained model traces (usable locally on
Qwen2.5-0.5B-Instruct AND on GPU for Qwen2.5-7B-Instruct / Llama-3.1-8B-Instruct at 4K/8K/32K):

  1. Pass 1 7B/8B Per-Head Mass-Deficit Forensic Ablation (from existing output/inference/*_eval.json
     joined with output/atlas/*_atlas.json): mechanistically explains why Qwen2.5-7B benefits from
     CAST-Calibrate while Llama-3.1-8B receives null/negative benefit.
  2. Section B — Matched-Byte Frontier ({10%, 15%, 20%, 25%, 31%, 50%}):
     Full BF16, Faithful 4-bit, Faithful 2-bit, Mixed-Precision (K4V2 / 4-bit+BF16), SnapKV,
     Attn Eviction + Safe Cal, 4-bit Quantized SnapKV, 4-bit Weighted Atoms, Haverbeck, BalanceKV,
     Faithful Attention Matching (overdetermined query bank) vs. underdetermined low-Q approx.
  3. Section C — 8-Calibrator Safe CAST-Calibrate Head-Level Comparison (on held-out future queries
     and common suffixes, measuring BOTH worst-case d_H and realized suffix error!).
  4. Section D — CAST-Quant Residual Structure & c_B Feasibility (measures residual mean energy &
     SVD BEFORE assuming structure; compares uncorrected vs scalar vs c_B vs byte-matched mixed-prec).
  5. Section E — Observability-Guided Per-Head Allocator (uniform vs addressability-only vs
     hist-attention-only vs output-error-only vs CAST-observability vs [ORACLE] at matched global bytes).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cast3.allocator import compare_all_allocators, profile_kv_head_candidates
from cast3.calibrate import eval_dH_pointwise_on_grid, fit_all_eight_calibrators
from cast3.eval_corpus import build_pass2_disjoint_workloads, format_verified_eval_prompt
from cast3.matched_byte_bench import run_matched_byte_frontier_on_head
from cast3.oracle_hybrid import _fit_snapkv, eval_weighted_atomic_state
from cast3.trace_capture import PINNED_MODELS, capture_pretrained_traces, load_model_and_tokenizer_with_rope


def analyze_pass1_qwen_vs_llama_mass_deficit() -> dict[str, Any]:
    """Forensic per-head mass-deficit comparison across Pass 1 Qwen7B vs Llama8B 4K & 8K runs."""
    out: dict[str, Any] = {}
    pairs = [
        ("qwen7b_4k", "output/inference/qwen7b_4k_eval.json", "output/atlas/qwen7b_4k_atlas.json"),
        ("qwen7b_8k", "output/inference/qwen7b_8k_eval.json", "output/atlas/qwen7b_8k_atlas.json"),
        ("llama8b_4k", "output/inference/llama8b_4k_eval.json", "output/atlas/llama8b_4k_atlas.json"),
        ("llama8b_8k", "output/inference/llama8b_8k_eval.json", "output/atlas/llama8b_8k_atlas.json"),
    ]
    for tag, eval_path, atlas_path in pairs:
        ep = Path(eval_path)
        if not ep.exists():
            continue
        data = json.loads(ep.read_text())
        per_pol_stats: dict[str, Any] = {}
        for pol in ("evict_cast_logpart", "evict_cast_dH", "snapkv_cast_dH"):
            log_cs: list[float] = []
            out_errs: list[float] = []
            lse_errs: list[float] = []
            by_layer_lc: dict[int, list[float]] = {}
            for doc in data.get("per_document", []):
                pinfo = doc.get("policies", {}).get(pol)
                if not pinfo:
                    continue
                diags = pinfo.get("teacher_forced", {}).get("compression_stats", {}).get("layer_diagnostics", {})
                for lkey, heads in diags.items():
                    l_idx = int(lkey.split("_")[1])
                    for h in heads:
                        lc = float(h["log_c"])
                        log_cs.append(lc)
                        out_errs.append(float(h.get("cal_out_err_mean", 0.0)))
                        lse_errs.append(float(h.get("cal_lse_err_mean", 0.0)))
                        by_layer_lc.setdefault(l_idx, []).append(lc)
            if not log_cs:
                continue
            arr = np.array(log_cs, dtype=np.float64)
            oe_arr = np.array(out_errs, dtype=np.float64)
            # KL delta vs corresponding uncalibrated baseline
            base_pol = "snapkv_uncalibrated" if pol.startswith("snapkv_") else "evict_uncalibrated"
            summ = data.get("document_bootstrap_summary", {})
            kl_pol = summ.get(pol, {}).get("next_token_kl_mean", {}).get("mean")
            kl_base = summ.get(base_pol, {}).get("next_token_kl_mean", {}).get("mean")
            kl_delta = round(float(kl_pol - kl_base), 6) if (kl_pol is not None and kl_base is not None) else None
            kl_rel_pct = round(100.0 * float(kl_pol - kl_base) / max(float(kl_base), 1e-12), 2) if kl_delta is not None else None
            per_pol_stats[pol] = {
                "n_head_obs": int(arr.size),
                "log_c_mean": round(float(np.mean(arr)), 4),
                "log_c_median": round(float(np.median(arr)), 4),
                "log_c_p25": round(float(np.quantile(arr, 0.25)), 4),
                "log_c_p75": round(float(np.quantile(arr, 0.75)), 4),
                "log_c_p90": round(float(np.quantile(arr, 0.90)), 4),
                "frac_gt_0_5": round(float(np.mean(arr > 0.5)), 4),
                "frac_gt_1_0": round(float(np.mean(arr > 1.0)), 4),
                "frac_lt_0_1": round(float(np.mean(arr < 0.1)), 4),
                "frac_negative": round(float(np.mean(arr < 0.0)), 4),
                "cal_out_err_mean": round(float(np.mean(oe_arr)), 4),
                "kl_delta_vs_uncal": kl_delta,
                "kl_rel_change_pct": kl_rel_pct,
                "layer_mean_log_c": {str(k): round(float(np.mean(v)), 4) for k, v in sorted(by_layer_lc.items())},
            }
        out[tag] = per_pol_stats
    return out


def eval_eight_calibrators_on_head(
    K_hist: np.ndarray,
    V_hist: np.ndarray,
    Q_cal: np.ndarray,
    Q_val: np.ndarray,
    Q_test: np.ndarray,
    scaling: float,
    keep_ratio: float = 0.20,
    H: int = 256,
    F_suf_val: np.ndarray | None = None,
    lse_suf_val: np.ndarray | None = None,
    F_suf_test: np.ndarray | None = None,
    lse_suf_test: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare ALL 8 Pass 2 calibrators on SnapKV eviction of one KV head (strictly disjoint Q_cal/Q_val/Q_test)."""
    L = K_hist.shape[0]
    m_slots = max(4, int(round(L * keep_ratio)))
    M_val = float(np.max(np.linalg.norm(V_hist.astype(np.float64), axis=1))) + 1e-12

    Kc, Vc, lwc = _fit_snapkv(K_hist, V_hist, Q_cal, m_slots, scaling)
    F_cal_t, lD_cal_t = eval_weighted_atomic_state(Q_cal, K_hist, V_hist, np.zeros(L), scaling)
    F_cal_h, lD_cal_h = eval_weighted_atomic_state(Q_cal, Kc, Vc, lwc, scaling)
    F_val_t, lD_val_t = eval_weighted_atomic_state(Q_val, K_hist, V_hist, np.zeros(L), scaling)
    F_val_h, lD_val_h = eval_weighted_atomic_state(Q_val, Kc, Vc, lwc, scaling)
    F_te_t, lD_te_t = eval_weighted_atomic_state(Q_test, K_hist, V_hist, np.zeros(L), scaling)
    F_te_h, lD_te_h = eval_weighted_atomic_state(Q_test, Kc, Vc, lwc, scaling)

    S_cal = (Q_cal @ K_hist.T) * scaling
    log_smax_cal = math.log(max(H, 1)) + np.max(S_cal, axis=1)
    S_val = (Q_val @ K_hist.T) * scaling
    log_smax_val = math.log(max(H, 1)) + np.max(S_val, axis=1)
    S_te = (Q_test @ K_hist.T) * scaling
    log_smax_te = math.log(max(H, 1)) + np.max(S_te, axis=1)

    cals = fit_all_eight_calibrators(
        F_cal_t, lD_cal_t, F_cal_h, lD_cal_h, M_val, float(L), float(Kc.shape[0]), log_smax_cal,
        F_val_true=F_val_t, logD_val_true=lD_val_t, F_val_hat=F_val_h, logD_val_hat=lD_val_h,
        F_suf_val=F_suf_val, logD_suf_val=lse_suf_val, log_smax_val=log_smax_val, H=H,
    )

    h_cal = lD_cal_t - lD_cal_h
    h_te = lD_te_t - lD_te_h
    grid_te = np.column_stack([
        np.full(Q_test.shape[0], -np.inf),
        np.minimum(log_smax_te, 0.5 * (lD_te_t + lD_te_h)),
        log_smax_te,
    ])

    out_cals: dict[str, Any] = {}
    for cname, cres in cals.items():
        lc = float(np.clip(cres.log_c, -6.0, 6.0))
        dH_te = eval_dH_pointwise_on_grid(F_te_t, lD_te_t, F_te_h, lD_te_h, grid_te, M_val, log_c=lc)
        lse_err = np.abs(h_te - lc)
        entry: dict[str, Any] = {
            "log_c": round(lc, 5),
            "test_lse_err_mean": round(float(np.mean(lse_err)), 5),
            "test_dH_mean": round(float(np.mean(dH_te)), 5),
            "test_dH_max": round(float(np.max(dH_te)), 5),
        }
        if F_suf_test is not None and lse_suf_test is not None:
            at = 1.0 / (1.0 + np.exp(np.clip(lse_suf_test - lD_te_t, -60.0, 60.0)))
            ah = 1.0 / (1.0 + np.exp(np.clip(lse_suf_test - (lD_te_h + lc), -60.0, 60.0)))
            Fmt = at[:, None] * F_te_t + (1.0 - at)[:, None] * F_suf_test
            Fmh = ah[:, None] * F_te_h + (1.0 - ah)[:, None] * F_suf_test
            entry["test_suffix_err_mean"] = round(float(np.mean(np.linalg.norm(Fmt - Fmh, axis=1))), 5)
        out_cals[cname] = entry

    return {
        "h_cal_min": round(float(np.min(h_cal)), 4),
        "h_cal_median": round(float(np.median(h_cal)), 4),
        "h_cal_max": round(float(np.max(h_cal)), 4),
        "h_test_min": round(float(np.min(h_te)), 4),
        "h_test_median": round(float(np.median(h_te)), 4),
        "calibrators": out_cals,
    }


def _aggregate_nested_dicts(records: list[dict[str, Any]], keys_path: list[str]) -> dict[str, float]:
    vals: dict[str, list[float]] = {}
    for rec in records:
        cur = rec
        for k in keys_path:
            cur = cur[k]
        for mk, mv in cur.items():
            if isinstance(mv, (int, float)) and not isinstance(mv, bool) and np.isfinite(mv):
                vals.setdefault(mk, []).append(float(mv))
    return {mk: round(float(np.mean(vs)), 5) for mk, vs in vals.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Pass 2 Sections B/C/D/E: Matched-Byte Frontier, Safe Calibrate, CAST-Quant, Allocator.")
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--revision", type=str, default="")
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--n-docs", type=int, default=2)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", type=str, default="bfloat16" if torch.cuda.is_available() else "float32")
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--out", type=str, default="output/pass2/frontier_and_allocator.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("=== 1. Forensic Pass 1 Per-Head Mass-Deficit Ablation (Qwen7B vs Llama8B) ===")
    p1_forensic = analyze_pass1_qwen_vs_llama_mass_deficit()
    for tag, pmap in p1_forensic.items():
        sc = pmap.get("snapkv_cast_dH", {})
        if sc:
            print(
                f"  {tag:12s} snapkv_cast_dH: mean_logc={sc['log_c_mean']:+.3f} "
                f"frac>0.5={sc['frac_gt_0_5']*100:5.1f}% frac<0.1={sc['frac_lt_0_1']*100:5.1f}% "
                f"KL_delta={sc['kl_delta_vs_uncal']} ({sc['kl_rel_change_pct']}%)"
            )

    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    rev = args.revision or PINNED_MODELS.get(args.model, {}).get("revision")
    print(f"\n=== 2. Capturing Real Pretrained Traces ({args.model}, max_length={args.max_length}) ===")
    model, tokenizer, rev = load_model_and_tokenizer_with_rope(
        args.model, revision=rev, max_length=args.max_length + 32,
        device=args.device, dtype=dtype_map[args.dtype], attn_implementation="sdpa",
    )
    n_layers = int(model.config.num_hidden_layers)
    layers = args.layers if args.layers else sorted({0, n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1})

    # Use disjoint test workloads
    tasks = build_pass2_disjoint_workloads(target_tokens=args.max_length, split="test", seed=args.seed, n_per_category=1)[: args.n_docs]

    frontier_records: list[dict[str, Any]] = []
    safe_cal_records: list[dict[str, Any]] = []
    all_head_profiles = []

    # Release initial model so capture_pretrained_traces manages VRAM cleanly across 7B/8B too
    del model
    if args.device == "cuda":
        torch.cuda.empty_cache()

    for doc_idx, task in enumerate(tasks):
        fmt = format_verified_eval_prompt(tokenizer, task, max_length=args.max_length, use_chat_template=True)
        text = str(fmt["prompt_text"])
        trace_list, _meta = capture_pretrained_traces(
            args.model, text, layers,
            revision=rev, max_length=args.max_length, device=args.device, dtype=dtype_map[args.dtype],
            doc_id=str(task["doc_id"]),
        )
        traces = {tr.layer_idx: tr for tr in trace_list}
        for l_idx in layers:
            tr = traces[l_idx]
            N_seq = tr.seq_len
            # Strictly causal split: [0, T_hist) history, [T_hist, T_val) Q_cal, [T_val, T_cut) Q_val, [T_cut, N_seq) Q_test!
            T_hist = int(0.60 * N_seq)
            T_val = int(0.70 * N_seq)
            T_cut = int(0.80 * N_seq)
            n_kv = tr.num_kv_heads
            grp = tr.gqa_group_size
            scaling = tr.scaling

            for kv_h in range(n_kv):
                K_all = tr.k_post[kv_h].astype(np.float64)
                V_all = tr.v[kv_h].astype(np.float64)
                K_hist, V_hist = K_all[:T_hist], V_all[:T_hist]
                q_heads = list(range(kv_h * grp, (kv_h + 1) * grp))

                # Subsample query banks proportionally across all GQA query heads sharing kv_h
                def _gather_q(a: int, b: int, cap: int) -> np.ndarray:
                    qs = np.vstack([tr.q_post[qh, a:b] for qh in q_heads]).astype(np.float64)
                    if qs.shape[0] > cap:
                        idx = np.linspace(0, qs.shape[0] - 1, cap, dtype=int)
                        return qs[idx]
                    return qs

                Q_causal_pool = _gather_q(max(8, T_hist // 4), T_val, 1024)
                Q_cal = _gather_q(T_hist, T_val, 192)
                Q_val = _gather_q(T_val, T_cut, 128)
                Q_test = _gather_q(T_cut, N_seq, 192)

                # Common future suffix for Q_val ([T_hist, T_val)) and Q_test ([T_hist, T_cut))
                K_suf_val, V_suf_val = K_all[T_hist:T_val], V_all[T_hist:T_val]
                F_suf_val, lse_suf_val = eval_weighted_atomic_state(Q_val, K_suf_val, V_suf_val, np.zeros(K_suf_val.shape[0]), scaling)
                K_suf_te, V_suf_te = K_all[T_hist:T_cut], V_all[T_hist:T_cut]
                F_suf_te, lse_suf_te = eval_weighted_atomic_state(Q_test, K_suf_te, V_suf_te, np.zeros(K_suf_te.shape[0]), scaling)

                # Section B & D: Matched-byte frontier + CAST-Quant feasibility
                fb = run_matched_byte_frontier_on_head(
                    K_hist, V_hist, Q_causal_pool, Q_cal, Q_test, scaling,
                    F_suf_test=F_suf_te, lse_suf_test=lse_suf_te, seed=args.seed + doc_idx * 100 + l_idx * 10 + kv_h,
                )
                frontier_records.append(fb)

                # Section C: 8-calibrator Safe CAST-Calibrate comparison
                sc = eval_eight_calibrators_on_head(
                    K_hist, V_hist, Q_cal, Q_val, Q_test, scaling,
                    keep_ratio=0.20, F_suf_val=F_suf_val, lse_suf_val=lse_suf_val,
                    F_suf_test=F_suf_te, lse_suf_test=lse_suf_te,
                )
                safe_cal_records.append(sc)

                # Section E: Profile head for global allocator (on doc 0 per model or pooled per doc)
                if doc_idx == 0:
                    prof = profile_kv_head_candidates(
                        head_id=f"L{l_idx}_KV{kv_h}", layer_idx=l_idx, kv_head_idx=kv_h,
                        K_hist=K_hist, V_hist=V_hist, Q_cal=Q_cal, Q_test=Q_test, scaling=scaling,
                        layer_sensitivity_w=1.0, F_suf_test=F_suf_te, lse_suf_test=lse_suf_te,
                        seed=args.seed,
                    )
                    all_head_profiles.append(prof)

    # Aggregate Matched-Byte Frontier across all (doc, layer, kv_head) units
    budgets = ["10pct", "15pct", "20pct", "25pct", "31pct", "50pct"]
    method_names = list(frontier_records[0]["matched_byte_frontier"]["10pct"].keys())
    frontier_summary: dict[str, dict[str, Any]] = {}
    for bk in budgets:
        frontier_summary[bk] = {}
        for mn in method_names:
            frontier_summary[bk][mn] = {
                "implementation": frontier_records[0]["matched_byte_frontier"][bk][mn]["implementation"],
                "byte_ratio_mean": round(float(np.mean([r["matched_byte_frontier"][bk][mn]["byte_ratio"] for r in frontier_records])), 4),
                "peak_byte_ratio_mean": round(float(np.mean([r["matched_byte_frontier"][bk][mn]["peak_byte_ratio"] for r in frontier_records])), 4),
                "fit_ms_mean": round(float(np.mean([r["matched_byte_frontier"][bk][mn]["fit_ms"] for r in frontier_records])), 3),
                **_aggregate_nested_dicts(frontier_records, ["matched_byte_frontier", bk, mn, "metrics"]),
            }

    anchor_names = list(frontier_records[0]["native_quant_anchors"].keys())
    anchors_summary = {
        an: {
            "byte_ratio_mean": round(float(np.mean([r["native_quant_anchors"][an]["byte_ratio"] for r in frontier_records])), 4),
            "peak_byte_ratio_mean": round(float(np.mean([r["native_quant_anchors"][an]["peak_byte_ratio"] for r in frontier_records])), 4),
            "fit_ms_mean": round(float(np.mean([r["native_quant_anchors"][an]["fit_ms"] for r in frontier_records])), 3),
            **_aggregate_nested_dicts(frontier_records, ["native_quant_anchors", an, "metrics"]),
        }
        for an in anchor_names
    }

    # Aggregate CAST-Quant feasibility (Section D)
    cq_summary: dict[str, Any] = {}
    for btag in ("2bit", "4bit"):
        res_struct = _aggregate_nested_dicts(frontier_records, ["cast_quant_feasibility", btag, "residual_structure"])
        mnames_cq = list(frontier_records[0]["cast_quant_feasibility"][btag]["methods"].keys())
        m_agg = {}
        for mn in mnames_cq:
            m_agg[mn] = {
                "byte_ratio_mean": round(float(np.mean([r["cast_quant_feasibility"][btag]["methods"][mn]["byte_ratio"] for r in frontier_records])), 4),
                "fit_ms_mean": round(float(np.mean([r["cast_quant_feasibility"][btag]["methods"][mn]["fit_ms"] for r in frontier_records])), 3),
                **_aggregate_nested_dicts(frontier_records, ["cast_quant_feasibility", btag, "methods", mn, "metrics"]),
            }
            if "certificate" in frontier_records[0]["cast_quant_feasibility"][btag]["methods"][mn]:
                m_agg[mn]["tau_cert_mean"] = round(float(np.mean([
                    r["cast_quant_feasibility"][btag]["methods"][mn]["certificate"]["tau_cert_upper"] for r in frontier_records
                ])), 4)
                m_agg[mn]["tau_actual_mean"] = round(float(np.mean([
                    r["cast_quant_feasibility"][btag]["methods"][mn]["certificate"]["tau_actual_exact"] for r in frontier_records
                ])), 4)
                m_agg[mn]["cert_all_valid"] = all(
                    r["cast_quant_feasibility"][btag]["methods"][mn]["certificate"]["cert_valid"] for r in frontier_records
                )
        cq_summary[btag] = {"residual_structure": res_struct, "methods": m_agg}

    # Aggregate 8-Calibrator Safe CAST-Calibrate comparison (Section C)
    cal_names = list(safe_cal_records[0]["calibrators"].keys())
    safe_cal_summary = {
        cn: _aggregate_nested_dicts(safe_cal_records, ["calibrators", cn])
        for cn in cal_names
    }

    # Section E: Global Observability-Guided Allocator across all profiled heads
    alloc_summary = compare_all_allocators(all_head_profiles)

    print("\n=== Section B: Matched-Byte Frontier Summary (20% & 31% Budgets) ===")
    for bk in ("10pct", "20pct", "31pct"):
        print(f"  Budget {bk}:")
        for mn, mv in frontier_summary[bk].items():
            print(
                f"    {mn:30s} B={mv['byte_ratio_mean']:.3f} out={mv['out_err_mean']:.4f} "
                f"lse={mv['lse_err_mean']:.4f} dH={mv['dH_mean']:.4f} suf={mv.get('suffix_err_mean', 0):.4f}"
            )

    print("\n=== Section C: 8-Calibrator Safe CAST-Calibrate (20% SnapKV) ===")
    for cn, cv in safe_cal_summary.items():
        print(
            f"  {cn:24s} log_c={cv['log_c']:+.4f} lse={cv['test_lse_err_mean']:.4f} "
            f"dH_mean={cv['test_dH_mean']:.4f} dH_max={cv['test_dH_max']:.4f} suf={cv.get('test_suffix_err_mean', 0):.4f}"
        )

    print("\n=== Section D: CAST-Quant Residual Structure & c_B Feasibility ===")
    for btag in ("2bit", "4bit"):
        rs = cq_summary[btag]["residual_structure"]
        print(f"  [{btag}] block_mean_frac={rs['block_mean_energy_frac']:.4f} (null={rs['null_isotropic_block_frac']:.4f}, excess={rs['block_mean_excess_ratio']:.2f}x) svd_top4={rs['svd_top4_energy_frac']:.3f}")
        for mn, mv in cq_summary[btag]["methods"].items():
            print(f"    {mn:36s} B={mv['byte_ratio_mean']:.3f} out={mv['out_err_mean']:.4f} lse={mv['lse_err_mean']:.4f} suf={mv.get('suffix_err_mean', 0):.4f}")

    print("\n=== Section E: Observability-Guided Allocator (20% & 31% Global Budgets) ===")
    for bk in ("15pct", "20pct", "25pct", "31pct"):
        print(f"  Global budget {bk}:")
        for obj, av in alloc_summary[bk].items():
            print(
                f"    {obj:22s} B={av['actual_byte_ratio']:.3f} out={av['mean_test_out_err']:.4f} "
                f"lse={av['mean_test_lse_err']:.4f} dH={av['mean_test_dH']:.4f} suf={av['mean_test_suffix_err']:.4f} fam={av['family_counts']}"
            )

    payload = {
        "model_id": args.model,
        "revision": rev,
        "max_length": args.max_length,
        "layers": layers,
        "n_units_evaluated": len(frontier_records),
        "n_heads_allocated": len(all_head_profiles),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "pass1_qwen_vs_llama_mass_deficit_forensic": p1_forensic,
        "section_b_native_quant_anchors": anchors_summary,
        "section_b_matched_byte_frontier": frontier_summary,
        "section_c_eight_calibrators": safe_cal_summary,
        "section_d_cast_quant": cq_summary,
        "section_e_allocator": alloc_summary,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved Pass 2 unified frontier/ablation/allocator report to {out_p}")


if __name__ == "__main__":
    main()
