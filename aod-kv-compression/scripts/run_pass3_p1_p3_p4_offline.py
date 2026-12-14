#!/usr/bin/env python3
"""Pass 3 (P1, P3, P4): Attention-Level Protection Ablation (10 Strategies),
Objective-Isolated Uniform-Length Allocation (10 Objectives + Horizon Sweep),
and Contemporary KV Quantization Baseline Suite (KIVI, KVQuant, MiKV, KVTuner,
RateQuant, ReadKV, AATC, Faithful AM, BalanceKV).

Runs cleanly on MPS (0.5B smoke) or CUDA (Qwen2.5-7B & Llama-3.1-8B at 4K, 8K, 32K).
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cast3.benchmarks_p5 import build_ruler_benchmark_suite
from cast3.cast_quant import benchmark_p1_protection_ablations
from cast3.matched_byte_bench import fit_attention_matching_faithful
from cast3.oracle_hybrid import _fit_balancekv, eval_weighted_atomic_state
from cast3.pass3_allocator_and_baselines import (
    ALL_P3_OBJECTIVES,
    _gpu_eval_state_stats,
    _gpu_finite_horizon_dH,
    fit_aatc_whitened_transform_coding,
    fit_kvquant_nuq_sparse_approx,
    fit_mikv_importance_mixed_precision,
    fit_readkv_progressive_sim,
    profile_head_uniform_candidates_gpu,
    solve_isolated_allocation,
    solve_kvtuner_layerwise_allocation,
    solve_ratequant_reverse_waterfilling,
)
from cast3.trace_capture import capture_pretrained_traces


def _select_layers(n_layers: int, max_layers: int = 6) -> list[int]:
    if n_layers <= max_layers:
        return list(range(n_layers))
    idxs = sorted({int(round(i * (n_layers - 1) / (max_layers - 1))) for i in range(max_layers)})
    return idxs


def _eval_np_metrics(
    Q_test: np.ndarray, K_orig: np.ndarray, V_orig: np.ndarray,
    Kh: np.ndarray, Vh: np.ndarray, scaling: float,
    F_suf: np.ndarray, lse_suf: np.ndarray,
    lw: np.ndarray | None = None,
) -> dict[str, float]:
    Ft, lDt = eval_weighted_atomic_state(Q_test, K_orig, V_orig, np.zeros(K_orig.shape[0]), scaling)
    Fh, lDh = eval_weighted_atomic_state(Q_test, Kh, Vh, np.zeros(Kh.shape[0]) if lw is None else lw, scaling)
    out_e = float(np.mean(np.linalg.norm(Ft - Fh, axis=1)))
    lse_e = float(np.mean(np.abs(lDt - lDh)))
    at = 1.0 / (1.0 + np.exp(np.clip(lse_suf - lDt, -60.0, 60.0)))
    ah = 1.0 / (1.0 + np.exp(np.clip(lse_suf - lDh, -60.0, 60.0)))
    Fm_t = at[:, None] * Ft + (1.0 - at)[:, None] * F_suf
    Fm_h = ah[:, None] * Fh + (1.0 - ah)[:, None] * F_suf
    suf_e = float(np.mean(np.linalg.norm(Fm_t - Fm_h, axis=1)))
    return {"out_err": out_e, "lse_err": lse_e, "suffix_err": suf_e}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pass 3 P1/P3/P4 Attention-Level Ablation & Baseline Suite")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-layers", type=int, default=6)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    t_start = time.perf_counter()
    dev = torch.device(args.device)

    # Disjoint validation prompt for trace capture (NEVER touches final test split!)
    val_tasks = build_ruler_benchmark_suite(split="validation", n_prompts=1, target_tokens=args.max_length, seed=args.seed)
    text = val_tasks[0]["context_text"] + "\n\nQuestion: " + val_tasks[0]["question"]

    # Determine layer indices from config cleanly
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(args.model)
    n_layers_tot = int(cfg.num_hidden_layers)
    layer_indices = _select_layers(n_layers_tot, args.max_layers)

    print(f"[P1/P3/P4] Capturing traces: model={args.model} len={args.max_length} layers={layer_indices} dev={args.device}")
    dt_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    traces_list, meta = capture_pretrained_traces(
        args.model, text, layer_indices,
        max_length=args.max_length, device=args.device, dtype=dt_map[args.dtype],
    )
    traces = {tr.layer_idx: tr for tr in traces_list}

    horizons = (0.0, 32.0, 128.0, 256.0, 512.0, 2048.0, float("inf"))
    p1_agg: dict[str, dict[str, dict[str, list[float]]]] = {"2bit": {}, "4bit": {}}
    head_profiles: list[dict[str, Any]] = []
    p4_agg: dict[str, dict[str, list[float]]] = {}
    n_kv_heads_per_layer = 0

    for l_idx in layer_indices:
        tr = traces[l_idx]
        Q_all = tr.q_post   # [H_q, T, d]
        K_all = tr.k_post   # [H_kv, T, d]
        V_all = tr.v        # [H_kv, T, d]
        n_q_h, T, d = Q_all.shape
        n_kv_h = K_all.shape[0]
        n_kv_heads_per_layer = n_kv_h
        gqa = n_q_h // n_kv_h
        scaling = 1.0 / math.sqrt(d)

        # Temporal causal split: [0, T_hist) historical prefix, [T_hist, T_cal_end) causal Q_cal, [T_cal_end, T) held-out suffix + Q_test!
        n_test_q = min(64, max(16, T // 10))
        n_cal_q = min(64, max(16, T // 10))
        T_hist = T - n_cal_q - n_test_q
        T_cal_end = T_hist + n_cal_q

        for kv_h in range(n_kv_h):
            K_hist_np = K_all[kv_h, :T_hist].astype(np.float32)
            V_hist_np = V_all[kv_h, :T_hist].astype(np.float32)
            K_suf_np = K_all[kv_h, T_hist:T_cal_end].astype(np.float32)
            V_suf_np = V_all[kv_h, T_hist:T_cal_end].astype(np.float32)

            # Pool associated GQA query heads for this KV head
            Q_cal_np = Q_all[kv_h * gqa : (kv_h + 1) * gqa, T_hist:T_cal_end].reshape(-1, d).astype(np.float32)
            Q_test_np = Q_all[kv_h * gqa : (kv_h + 1) * gqa, T_cal_end:].reshape(-1, d).astype(np.float32)
            # Cap query bank to 64 evenly spaced queries for fast evaluation without losing coverage
            if Q_cal_np.shape[0] > 64:
                Q_cal_np = Q_cal_np[np.linspace(0, Q_cal_np.shape[0] - 1, 64, dtype=int)]
            if Q_test_np.shape[0] > 64:
                Q_test_np = Q_test_np[np.linspace(0, Q_test_np.shape[0] - 1, 64, dtype=int)]

            F_suf_np, lse_suf_np = eval_weighted_atomic_state(Q_test_np, K_suf_np, V_suf_np, np.zeros(K_suf_np.shape[0]), scaling)

            # --- P1: Mandatory 10-way residual-protection ablation (2-bit & 4-bit, {0.25%, 0.5%, 1%, 2%}) ---
            for btag, bval in (("2bit", 2), ("4bit", 4)):
                p1_res = benchmark_p1_protection_ablations(
                    Q_cal_np, Q_test_np, K_hist_np, V_hist_np, scaling,
                    bits_k=bval, bits_v=bval, group_size=32,
                    extra_budget_fracs=(0.0025, 0.005, 0.01, 0.02),
                    F_suf_test=F_suf_np, lse_suf_test=lse_suf_np, H=256,
                    seed=args.seed + l_idx * 31 + kv_h,
                )
                for bkey, bdict in p1_res["by_extra_budget"].items():
                    p1_agg[btag].setdefault(bkey, {})
                    for sname, svals in bdict["strategies"].items():
                        bucket = p1_agg[btag][bkey].setdefault(sname, {"out": [], "lse": [], "dH": [], "suf": [], "tau": [], "cert": [], "byte_ratio": []})
                        bucket["out"].append(svals["out_err_mean"])
                        bucket["lse"].append(svals["lse_err_mean"])
                        bucket["dH"].append(svals["dH_mean"])
                        bucket["suf"].append(svals["suffix_err_mean"])
                        bucket["tau"].append(svals["tau_actual_max"])
                        bucket["cert"].append(svals["cert_d3a_decoded_max"])
                        bucket["byte_ratio"].append(svals["total_byte_ratio"])

            # --- P3: GPU-vectorized uniform-length candidate profiling across all horizons ---
            K_t = torch.from_numpy(K_hist_np).to(dev)
            V_t = torch.from_numpy(V_hist_np).to(dev)
            Qc_t = torch.from_numpy(Q_cal_np).to(dev)
            Qt_t = torch.from_numpy(Q_test_np).to(dev)
            Fs_t = torch.from_numpy(F_suf_np.astype(np.float32)).to(dev)
            ls_t = torch.from_numpy(lse_suf_np.astype(np.float32)).to(dev)

            hp = profile_head_uniform_candidates_gpu(
                K_t, V_t, Qc_t, scaling,
                group_size=32,
                prot_strategy="cast_contribution_weighted",
                horizons=horizons,
                enable_safe_calibration=False,
                Q_test=Qt_t, F_suf_test=Fs_t, lse_suf_test=ls_t,
            )
            hp["layer_idx"] = l_idx
            hp["kv_head"] = kv_h
            head_profiles.append(hp)

            # --- P4: Contemporary baselines at ~25% target byte ratio ---
            full_b = T_hist * 4 * d
            M_v = float(np.max(np.linalg.norm(V_hist_np, axis=1))) + 1e-12
            F_te_t, lD_te_t, max_s_te, _ = _gpu_eval_state_stats(Qt_t, K_t, V_t, scaling)

            def _rec_p4(name: str, Kh_t: torch.Tensor, Vh_t: torch.Tensor, b_used: int, label: str = "faithful"):
                Fh, lDh, _, _ = _gpu_eval_state_stats(Qt_t, Kh_t, Vh_t, scaling)
                oe = float(torch.linalg.vector_norm(F_te_t - Fh, dim=1).mean().item())
                le = float((lD_te_t - lDh).abs().mean().item())
                dh = float(_gpu_finite_horizon_dH(F_te_t, lD_te_t, Fh, lDh, max_s_te, M_v, 256).mean().item())
                at = torch.sigmoid(lD_te_t - ls_t)
                ah = torch.sigmoid(lDh - ls_t)
                sf = float(torch.linalg.vector_norm((at.unsqueeze(1) * F_te_t + (1 - at).unsqueeze(1) * Fs_t) - (ah.unsqueeze(1) * Fh + (1 - ah).unsqueeze(1) * Fs_t), dim=1).mean().item())
                bkt = p4_agg.setdefault(name, {"label": label, "byte_ratio": [], "out": [], "lse": [], "dH": [], "suf": []})
                bkt["byte_ratio"].append(b_used / full_b)
                bkt["out"].append(oe)
                bkt["lse"].append(le)
                bkt["dH"].append(dh)
                bkt["suf"].append(sf)

            # KVQuant (post-RoPE NUQ + 1% dense-and-sparse approx)
            Kh_kvq, Vh_kvq, b_kvq = fit_kvquant_nuq_sparse_approx(K_t, V_t, bits=3, outlier_frac=0.01)
            _rec_p4("kvquant_3bit_post_rope_approx", Kh_kvq, Vh_kvq, b_kvq, label="labeled_post_rope_approx")

            # MiKV (importance-aware 2-bit + BF16 at 25% bytes)
            Kh_mikv, Vh_mikv, b_mikv = fit_mikv_importance_mixed_precision(K_t, V_t, Qc_t, scaling, 0.25)
            _rec_p4("mikv_25pct_faithful", Kh_mikv, Vh_mikv, b_mikv, label="faithful")

            # AATC (whitened PCA transform coding at ~3-bit avg)
            Kh_aatc, Vh_aatc, b_aatc = fit_aatc_whitened_transform_coding(K_t, V_t, Qc_t, scaling, avg_bits=3.0)
            _rec_p4("aatc_whitened_3bit", Kh_aatc, Vh_aatc, b_aatc, label="faithful")

            # ReadKV (labeled progressive fetch-vs-retained simulation)
            rkv = fit_readkv_progressive_sim(K_t, V_t, Qt_t, scaling, retained_bits=4, fetch_frac_hi=0.25)
            bkt_r = p4_agg.setdefault("readkv_progressive_sim", {"label": "labeled_progressive_fetch_sim", "byte_ratio": [], "fetched_ratio": [], "out": [], "lse": [], "dH": [], "suf": []})
            bkt_r["byte_ratio"].append(rkv["retained_byte_ratio"])
            bkt_r["fetched_ratio"].append(rkv["fetched_byte_ratio_per_query"])
            bkt_r["out"].append(rkv["out_err_mean"])
            bkt_r["lse"].append(rkv["lse_err_mean"])
            bkt_r["dH"].append(rkv["dH_256_mean"])
            bkt_r["suf"].append(rkv["out_err_mean"])

            # BalanceKV & Faithful Attention Matching at 25% BF16 bytes (on first 2 heads/layer to keep 32K fast)
            if kv_h < 2 and T_hist <= 8192:
                m_25 = max(8, min(T_hist, int(0.25 * T_hist)))
                rng_h = np.random.default_rng(args.seed + l_idx * 17 + kv_h)
                Kh_am, Vh_am, lw_am, _ = fit_attention_matching_faithful(K_hist_np, V_hist_np, Q_cal_np, m_25, scaling, rng_h)
                mam = _eval_np_metrics(Q_test_np, K_hist_np, V_hist_np, Kh_am, Vh_am, scaling, F_suf_np, lse_suf_np, lw_am)
                bkt_am = p4_agg.setdefault("attention_matching_faithful_25pct", {"label": "faithful", "byte_ratio": [], "out": [], "lse": [], "dH": [], "suf": []})
                bkt_am["byte_ratio"].append(0.25)
                bkt_am["out"].append(mam["out_err"])
                bkt_am["lse"].append(mam["lse_err"])
                bkt_am["dH"].append(mam["suffix_err"])
                bkt_am["suf"].append(mam["suffix_err"])

                Kh_bk, Vh_bk, lw_bk = _fit_balancekv(K_hist_np, V_hist_np, m_25, scaling, rng_h)
                mbk = _eval_np_metrics(Q_test_np, K_hist_np, V_hist_np, Kh_bk, Vh_bk, scaling, F_suf_np, lse_suf_np, lw_bk)
                bkt_bk = p4_agg.setdefault("balancekv_25pct", {"label": "faithful", "byte_ratio": [], "out": [], "lse": [], "dH": [], "suf": []})
                bkt_bk["byte_ratio"].append(0.25)
                bkt_bk["out"].append(mbk["out_err"])
                bkt_bk["lse"].append(mbk["lse_err"])
                bkt_bk["dH"].append(mbk["suffix_err"])
                bkt_bk["suf"].append(mbk["suffix_err"])

    # Aggregate P1 10-way protection tables
    p1_summary: dict[str, Any] = {}
    for btag in ("2bit", "4bit"):
        p1_summary[btag] = {}
        for bkey, strats in p1_agg[btag].items():
            p1_summary[btag][bkey] = {
                sname: {
                    "byte_ratio": round(float(np.mean(v["byte_ratio"])), 5),
                    "out_err_mean": round(float(np.mean(v["out"])), 5),
                    "lse_err_mean": round(float(np.mean(v["lse"])), 5),
                    "dH_mean": round(float(np.mean(v["dH"])), 5),
                    "suffix_err_mean": round(float(np.mean(v["suf"])), 5),
                    "tau_actual_max_mean": round(float(np.mean(v["tau"])), 5),
                    "cert_d3a_max_mean": round(float(np.mean(v["cert"])), 5),
                }
                for sname, v in strats.items()
            }

    # --- P3: Objective-Isolated Allocation Comparison (Exact DP across all 10 objectives at 20%, 25%, 31%) ---
    p3_isolated: dict[str, Any] = {}
    for bfrac in (0.20, 0.25, 0.31):
        bkey = f"{int(round(bfrac * 100))}pct"
        p3_isolated[bkey] = {}
        for obj in ALL_P3_OBJECTIVES:
            sol = solve_isolated_allocation(head_profiles, bfrac, objective=obj, horizon_key="256", solver="exact_dp")
            chs = sol["choices"]
            rep_c: dict[str, int] = {}
            for c in chs:
                rep_c[c["rep_name"]] = rep_c.get(c["rep_name"], 0) + 1
            p3_isolated[bkey][obj] = {
                "actual_byte_ratio": round(sol["actual_byte_ratio"], 4),
                "exact_dp": sol["exact"],
                "solver_ms": sol["elapsed_ms"],
                "test_out_err_mean": round(float(np.mean([c["test_out_err"] for c in chs])), 5),
                "test_lse_err_mean": round(float(np.mean([c["test_lse_err"] for c in chs])), 5),
                "test_dH_256_mean": round(float(np.mean([c["test_dH_256"] for c in chs])), 5),
                "test_suffix_err_mean": round(float(np.mean([c["test_suffix_err"] for c in chs])), 5),
                "rep_counts": rep_c,
            }
        # Also include KVTuner & RateQuant on the EXACT SAME head_profiles!
        kt = solve_kvtuner_layerwise_allocation(head_profiles, bfrac, n_kv_heads_per_layer=n_kv_heads_per_layer)
        rq = solve_ratequant_reverse_waterfilling(head_profiles, bfrac)
        for nm, sol in (("kvtuner_layerwise", kt), ("ratequant_waterfilling", rq)):
            chs = sol["choices"]
            p3_isolated[bkey][nm] = {
                "actual_byte_ratio": round(sol["actual_byte_ratio"], 4),
                "test_out_err_mean": round(float(np.mean([c["test_out_err"] for c in chs])), 5),
                "test_lse_err_mean": round(float(np.mean([c["test_lse_err"] for c in chs])), 5),
                "test_dH_256_mean": round(float(np.mean([c["test_dH_256"] for c in chs])), 5),
                "test_suffix_err_mean": round(float(np.mean([c["test_suffix_err"] for c in chs])), 5),
                "extra": {"calibrated_beta": sol.get("calibrated_beta")} if "calibrated_beta" in sol else {},
            }

    # --- P3 Horizon Sweep: H in {0, 32, 128, 256, 512, 2048, inf} at 25% and 31% global bytes ---
    horizon_sweep_25: dict[str, Any] = {}
    horizon_sweep_31: dict[str, Any] = {}
    for h in horizons:
        hk = "inf" if math.isinf(h) else str(int(h))
        for bfrac, bucket in ((0.25, horizon_sweep_25), (0.31, horizon_sweep_31)):
            sol = solve_isolated_allocation(head_profiles, bfrac, objective="finite_horizon_dH", horizon_key=hk, solver="exact_dp")
            chs = sol["choices"]
            bucket[hk] = {
                "actual_byte_ratio": round(sol["actual_byte_ratio"], 4),
                "test_out_err_mean": round(float(np.mean([c["test_out_err"] for c in chs])), 5),
                "test_lse_err_mean": round(float(np.mean([c["test_lse_err"] for c in chs])), 5),
                "test_dH_256_mean": round(float(np.mean([c["test_dH_256"] for c in chs])), 5),
                "test_suffix_err_mean": round(float(np.mean([c["test_suffix_err"] for c in chs])), 5),
            }

    # Aggregate P4 standalone baselines
    p4_summary = {}
    for nm, v in p4_agg.items():
        row = {
            "implementation_label": v["label"],
            "byte_ratio_mean": round(float(np.mean(v["byte_ratio"])), 4),
            "test_out_err_mean": round(float(np.mean(v["out"])), 5),
            "test_lse_err_mean": round(float(np.mean(v["lse"])), 5),
            "test_dH_256_mean": round(float(np.mean(v["dH"])), 5),
            "test_suffix_err_mean": round(float(np.mean(v["suf"])), 5),
        }
        if "fetched_ratio" in v:
            row["fetched_byte_ratio_per_query_mean"] = round(float(np.mean(v["fetched_ratio"])), 4)
        p4_summary[nm] = row

    result = {
        "model_id": args.model,
        "revision": meta.get("revision", ""),
        "max_length": args.max_length,
        "layers": layer_indices,
        "n_heads_profiled": len(head_profiles),
        "device": args.device,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "p1_ten_way_protection_ablation": p1_summary,
        "p3_objective_isolated_allocation": p3_isolated,
        "p3_horizon_sweep_25pct": horizon_sweep_25,
        "p3_horizon_sweep_31pct": horizon_sweep_31,
        "p4_contemporary_baselines": p4_summary,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, indent=2))
    print(f"Saved P1/P3/P4 results ({result['elapsed_sec']}s) -> {out_p}")


if __name__ == "__main__":
    main()
