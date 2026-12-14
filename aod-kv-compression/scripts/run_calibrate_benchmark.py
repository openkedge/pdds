#!/usr/bin/env python3
"""Workstream C Benchmark: Evaluate all 4 CAST-Calibrate algorithms across 5 compression policies.

Policies tested (strictly causal on Q_cal; evaluated on held-out Q_test with global merge):
  1. random_eviction
  2. recent_window
  3. top_k_eviction       (top-k keys by max calibration score)
  4. attention_eviction   (SnapKV/H2O-style mean calibration attention weight)
  5. weighted_compaction  (Zweiger et al. Attention Matching: RMS keys + NNLS weights + OLS C_v)

Calibrators tested on EVERY compressed state:
  0. uncalibrated         (log c = 0)
  1. uniform_T_over_k     (log c = log(T / k))
  2. minimax_log_partition
  3. minimax_thompson_lift
  4. minimax_dH_direct    (exact quasiconvex epigraph-bisection solver)

Evaluates on:
  - The 4,096-token heavy-tailed synthetic head (reproducing Workstream A + extending to all 4 calibrators x 5 policies)
  - All 4 canonical synthetic regimes (`sink_plus_smooth`, `heavy_tail_hybrid`, `delayed_needle_shift`, `low_coherence_hard`)
  - Optionally a pretrained HuggingFace model (`--model ...`) for execution on GPU work machines.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cast3.calibrate import (
    build_suffix_mass_grid,
    eval_dH_pointwise_on_grid,
    exact_thompson_distance,
    fit_all_four_calibrators,
)
from cast3.oracle_hybrid import (
    _fit_attention_matching,
    combine_prefix_and_suffix,
    eval_weighted_atomic_state,
)
from cast3.trace_capture import generate_synthetic_suite


def compress_by_policy(
    policy: str,
    K_hist: np.ndarray,
    V_hist: np.ndarray,
    Q_cal: np.ndarray,
    k_keep: int,
    scaling: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compress (K_hist, V_hist) strictly causally using Q_cal; returns (K_c, V_c, log_w, eff_kept_mass)."""
    T = K_hist.shape[0]
    k_keep = max(2, min(T, k_keep))

    if policy == "random_eviction":
        idx = np.sort(rng.choice(T, size=k_keep, replace=False))
        return K_hist[idx], V_hist[idx], np.zeros(k_keep), float(k_keep)

    if policy == "recent_window":
        # Keep 2 initial sinks + (k_keep - 2) most recent tokens
        n_sinks = min(2, k_keep // 2)
        n_rec = k_keep - n_sinks
        idx = np.unique(np.concatenate([np.arange(n_sinks), np.arange(T - n_rec, T)]))
        return K_hist[idx], V_hist[idx], np.zeros(idx.size), float(idx.size)

    S_cal = (Q_cal @ K_hist.T) * scaling
    if policy == "top_k_eviction":
        max_scores = np.max(S_cal, axis=0)
        idx = np.sort(np.argpartition(max_scores, -k_keep)[-k_keep:])
        return K_hist[idx], V_hist[idx], np.zeros(k_keep), float(k_keep)

    if policy == "attention_eviction":
        m = np.max(S_cal, axis=1, keepdims=True)
        W = np.exp(S_cal - m)
        P = W / np.maximum(np.sum(W, axis=1, keepdims=True), 1e-300)
        imp = np.mean(P, axis=0)
        idx = np.sort(np.argpartition(imp, -k_keep)[-k_keep:])
        return K_hist[idx], V_hist[idx], np.zeros(k_keep), float(k_keep)

    if policy == "weighted_compaction":
        Ck, Cv, beta = _fit_attention_matching(K_hist, V_hist, Q_cal, k_keep, scaling)
        # Effective kept atomic weight sum = sum exp(beta) (already mass-matched; T / eff_mass ~ 1)
        eff_mass = float(np.sum(np.exp(np.clip(beta, -30.0, 30.0))))
        return Ck, Cv, beta, max(eff_mass, 1e-6)

    raise ValueError(f"Unknown policy: {policy}")


def evaluate_calibration_on_head(
    Q_cal: np.ndarray,
    Q_test: np.ndarray,
    K_hist: np.ndarray,
    V_hist: np.ndarray,
    *,
    scaling: float,
    keep_ratio: float = 0.10,
    H: int = 256,
    seed: int = 42,
    K_suf: np.ndarray | None = None,
    V_suf: np.ndarray | None = None,
    F_suf_test: np.ndarray | None = None,
    lse_suf_test: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate all 5 compression policies x all 4 calibrators (+ uncalibrated) on one head."""
    rng = np.random.default_rng(seed)
    T = K_hist.shape[0]
    k_keep = max(2, int(round(T * keep_ratio)))
    M_hist = float(np.max(np.linalg.norm(V_hist, axis=1)))
    M = M_hist
    if V_suf is not None and V_suf.size > 0:
        M = max(M, float(np.max(np.linalg.norm(V_suf, axis=1))))

    # Pre-eviction exact reference statistics on Q_cal (REQUIRED before irreversible eviction!)
    F_cal_true, logD_cal_true = eval_weighted_atomic_state(Q_cal, K_hist, V_hist, np.zeros(T), scaling)
    F_test_true, logD_test_true = eval_weighted_atomic_state(Q_test, K_hist, V_hist, np.zeros(T), scaling)

    # Suffix score bounds on Q_cal and Q_test
    S_cal_full = (Q_cal @ K_hist.T) * scaling
    S_test_full = (Q_test @ K_hist.T) * scaling
    log_wmax_cal = np.max(S_cal_full, axis=1)
    log_wmin_cal = np.min(S_cal_full, axis=1)
    log_smax_cal = math.log(max(H, 1)) + log_wmax_cal

    log_wmax_test = np.max(S_test_full, axis=1)
    log_wmin_test = np.min(S_test_full, axis=1)
    if K_suf is not None and K_suf.size > 0:
        S_test_suf = (Q_test @ K_suf.T) * scaling
        log_wmax_test = np.maximum(log_wmax_test, np.max(S_test_suf, axis=1))
        log_wmin_test = np.minimum(log_wmin_test, np.min(S_test_suf, axis=1))
    log_smax_test = math.log(max(H, 1)) + log_wmax_test

    F_cont_true = None
    if F_suf_test is not None and lse_suf_test is not None:
        F_cont_true = combine_prefix_and_suffix(F_test_true, logD_test_true, F_suf_test, lse_suf_test)

    policies = [
        "random_eviction",
        "recent_window",
        "top_k_eviction",
        "attention_eviction",
        "weighted_compaction",
    ]
    out_policies: dict[str, Any] = {}

    for pol in policies:
        Kc, Vc, lw, eff_mass = compress_by_policy(pol, K_hist, V_hist, Q_cal, k_keep, scaling, rng)
        F_cal_hat, logD_cal_hat = eval_weighted_atomic_state(Q_cal, Kc, Vc, lw, scaling)
        F_test_hat, logD_test_hat = eval_weighted_atomic_state(Q_test, Kc, Vc, lw, scaling)

        # Fit all 4 calibrators strictly on Q_cal (ZERO leakage from Q_test!)
        cals = fit_all_four_calibrators(
            F_cal_true, logD_cal_true, F_cal_hat, logD_cal_hat, M,
            T_orig=float(T), k_kept=eff_mass,
            log_smax_cal=log_smax_cal,
            log_wmin_cal=log_wmin_cal, log_wmax_cal=log_wmax_cal, H=H,
            dH_mode="continuous",
            cert_scope="sampled_empirical_Q_cal",
        )

        # Shared dense test suffix grid across calibrators for exact apples-to-apples d_H evaluation
        # Build union grid spanning all calibrated log_c values
        test_grid_base = build_suffix_mass_grid(
            logD_test_true, logD_test_hat, log_smax_test,
            mode="continuous", log_wmin=log_wmin_test, log_wmax=log_wmax_test, H=H, n_grid=64,
        )
        # Also evaluate exact prefix output error (invariant to scalar c!)
        e_test = np.linalg.norm(F_test_true - F_test_hat, axis=1)

        pol_res: dict[str, Any] = {
            "k_kept": int(Kc.shape[0]),
            "prefix_out_err_mean": round(float(np.mean(e_test)), 5),
            "prefix_out_err_max": round(float(np.max(e_test)), 5),
            "calibrators": {},
        }

        for cname, cres in cals.items():
            # Apply scalar log-mass correction GLOBALLY (never renormalizing independently!)
            lD_test_c = logD_test_hat + cres.log_c
            log_mass_err = np.abs(logD_test_true - lD_test_c)
            tau_test = exact_thompson_distance(F_test_true, logD_test_true, F_test_hat, lD_test_c, M)
            # Re-center grid around this calibrator's sqrt(c D D_hat) too
            g_c = build_suffix_mass_grid(
                logD_test_true, lD_test_c, log_smax_test, mode="continuous", n_grid=48
            )
            g_union = np.concatenate([test_grid_base, g_c], axis=1)
            dH_test = eval_dH_pointwise_on_grid(
                F_test_true, logD_test_true, F_test_hat, lD_test_c, g_union, M, log_c=0.0
            )
            entry: dict[str, Any] = {
                "log_c": round(cres.log_c, 5),
                "cal_objective": round(cres.objective_value, 5) if np.isfinite(cres.objective_value) else None,
                "is_flat_plateau": cres.is_flat_plateau,
                "test_lse_err_mean": round(float(np.mean(log_mass_err)), 5),
                "test_lse_err_max": round(float(np.max(log_mass_err)), 5),
                "test_tau_mean": round(float(np.mean(tau_test)), 5),
                "test_tau_max": round(float(np.max(tau_test)), 5),
                "test_dH_mean": round(float(np.mean(dH_test)), 5),
                "test_dH_max": round(float(np.max(dH_test)), 5),
            }
            if F_cont_true is not None and F_suf_test is not None and lse_suf_test is not None:
                # Global merge restoring log_c into prefix partition mass!
                F_cont_hat = combine_prefix_and_suffix(F_test_hat, lD_test_c, F_suf_test, lse_suf_test)
                cont_err = np.linalg.norm(F_cont_true - F_cont_hat, axis=1)
                entry["realized_suffix_err_mean"] = round(float(np.mean(cont_err)), 5)
                entry["realized_suffix_err_max"] = round(float(np.max(cont_err)), 5)
            pol_res["calibrators"][cname] = entry
        out_policies[pol] = pol_res

    return {"T": T, "k_keep": k_keep, "H": H, "M": round(M, 4), "policies": out_policies}


def main() -> None:
    ap = argparse.ArgumentParser(description="Workstream C CAST-Calibrate Benchmark across 5 compression policies.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--T", type=int, default=4096)
    ap.add_argument("--keep-ratio", type=float, default=0.10)
    ap.add_argument("--H", type=int, default=256)
    ap.add_argument("--out", type=str, default="output/verification/calibrate_synthetic_benchmark.json")
    args = ap.parse_args()

    # 1. Heavy-tailed 4,096-token synthetic benchmark (exact same data distribution as cast3_geometry_diagnostic.py)
    rng = np.random.default_rng(args.seed)
    d = 128
    U_bg = rng.normal(0, 1.0, size=(args.T, 12))
    V_bg = rng.normal(0, 0.35, size=(12, d))
    K = U_bg @ V_bg + rng.normal(0, 0.08, size=(args.T, d))
    n_needles = max(4, int(0.02 * args.T))
    needle_idx = rng.choice(args.T, size=n_needles, replace=False)
    K[needle_idx] *= 3.5
    V = rng.normal(0, 0.25, size=(args.T, d))
    Q_cal = rng.normal(0, 0.8, size=(128, d))
    Q_test = rng.normal(0, 0.8, size=(128, d))
    # Also simulate a realistic 256-token common future suffix from the same key/value distribution!
    U_suf = rng.normal(0, 1.0, size=(args.H, 12))
    K_suf = U_suf @ V_bg + rng.normal(0, 0.08, size=(args.H, d))
    V_suf = rng.normal(0, 0.25, size=(args.H, d))
    F_suf_test, lse_suf_test = eval_weighted_atomic_state(
        Q_test, K_suf, V_suf, np.zeros(args.H), 1.0 / math.sqrt(d)
    )

    heavy_4096 = evaluate_calibration_on_head(
        Q_cal, Q_test, K, V,
        scaling=1.0 / math.sqrt(d), keep_ratio=args.keep_ratio, H=args.H, seed=args.seed,
        K_suf=K_suf, V_suf=V_suf, F_suf_test=F_suf_test, lse_suf_test=lse_suf_test,
    )

    # 2. All 4 canonical synthetic regimes from trace_capture.py (causal boundary T_cut = 65% of 512)
    traces = generate_synthetic_suite(seed=20261207, seq_len=512)
    regimes_out = {}
    for tr in traces:
        N = tr.seq_len
        T_cut = int(0.65 * N)
        n_fut = N - T_cut
        K_h = tr.k_post[0, :T_cut].astype(np.float64)
        V_h = tr.v[0, :T_cut].astype(np.float64)
        K_s = tr.k_post[0, T_cut:N].astype(np.float64)
        V_s = tr.v[0, T_cut:N].astype(np.float64)
        q_heads = tr.q_heads_for_kv(0)
        Q_c = np.vstack([tr.q_post[qh, :T_cut].astype(np.float64) for qh in q_heads])
        Q_c = Q_c[np.linspace(0, Q_c.shape[0] - 1, min(192, Q_c.shape[0]), dtype=int)]
        Q_t_by_h = [tr.q_post[qh, T_cut:N].astype(np.float64) for qh in q_heads]
        Q_t = np.vstack(Q_t_by_h)
        # Realized causal suffix states per test query
        F_s_list, lse_s_list = [], []
        for Qh in Q_t_by_h:
            S_ss = (Qh @ K_s.T) * tr.scaling
            mask = np.tril(np.ones((n_fut, n_fut), dtype=bool))
            S_ss = np.where(mask, S_ss, -np.inf)
            rm = np.max(S_ss, axis=1, keepdims=True)
            W_ss = np.where(mask, np.exp(S_ss - rm), 0.0)
            D_ss = np.sum(W_ss, axis=1)
            lse_s_list.append(rm[:, 0] + np.log(np.maximum(D_ss, 1e-300)))
            F_s_list.append((W_ss @ V_s) / np.maximum(D_ss[:, None], 1e-300))
        regimes_out[tr.doc_id] = evaluate_calibration_on_head(
            Q_c, Q_t, K_h, V_h,
            scaling=tr.scaling, keep_ratio=0.20, H=n_fut, seed=20261207,
            K_suf=K_s, V_suf=V_s,
            F_suf_test=np.vstack(F_s_list), lse_suf_test=np.concatenate(lse_s_list),
        )

    payload = {
        "heavy_tailed_4096": heavy_4096,
        "canonical_regimes_512": regimes_out,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n")

    print("=== CAST-Calibrate Benchmark: 4,096-Token Heavy-Tailed Synthetic Head (H=256, keep=10%) ===")
    for pol, pdata in heavy_4096["policies"].items():
        print(f"\nPolicy: {pol} (prefix_out_mean={pdata['prefix_out_err_mean']:.4f}, max={pdata['prefix_out_err_max']:.4f})")
        for cname, st in pdata["calibrators"].items():
            print(
                f"  {cname:22s} log_c={st['log_c']:+7.4f} | "
                f"lse_max={st['test_lse_err_max']:.4f} | tau_max={st['test_tau_max']:.4f} | "
                f"dH_max={st['test_dH_max']:.4f} (mean={st['test_dH_mean']:.4f}) | "
                f"suf_mean={st.get('realized_suffix_err_mean', float('nan')):.4f}"
            )
    print(f"\nSaved full benchmark JSON to {out_p}")


if __name__ == "__main__":
    main()
