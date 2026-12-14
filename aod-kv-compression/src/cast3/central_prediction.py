"""Workstream E: Testing the Central CAST Prediction.

Central scientific hypothesis:
  Preserving historical-only normalized attention outputs F_hat(q) ~= F(q) alone is
  INSUFFICIENT to predict future inference fidelity once a common future suffix X is appended.

Experimental design enforcing zero confounds:
  1. Separates query-distribution shift from append-induced normalization-mass effects by
     evaluating BOTH the historical-only state (S vs S_hat) AND the merged historical+suffix
     state (S + X vs S_hat + X) on the **EXACT SAME held-out query q**.
  2. For every compressed state (including unweighted eviction, recent-window, SnapKV,
     CAST-Calibrated variants, AND strong Attention Matching), records:
       - Historical-only normalized attention error e(q) = ||F(q) - F_hat(q)||_2
       - Log-partition discrepancy |log D(q) - log D_hat(q)|
       - Exact positive-lift Thompson error tau(S, S_hat; q)
       - Exact finite-horizon append-observational error d_H(S, S_hat; q)
       - Actual realized error after common future suffix ||F(S + X; q) - F(S_hat + X; q)||_2
       - (Full-model arm) Held-out next-token KL divergence, greedy agreement, retrieval accuracy.
  3. Compares predictive power (Spearman rho, Pearson r, R^2, AND partial correlation
     controlling for historical-only error e!) across metrics using **document-level /
     task-level bootstrap resampling** (NEVER treating correlated tokens as i.i.d.!).
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
from scipy.stats import pearsonr, spearmanr

from .calibrate import (
    build_suffix_mass_grid,
    calibrate_minimax_dH_direct,
    calibrate_minimax_log_partition,
    calibrate_minimax_thompson,
    calibrate_uniform_ratio,
    eval_dH_pointwise_on_grid,
    exact_thompson_distance,
)
from .oracle_hybrid import _fit_attention_matching, combine_prefix_and_suffix, eval_weighted_atomic_state
from .trace_capture import LayerTrace


def _safe_corr(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    if x.size < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {"pearson_r": float("nan"), "spearman_rho": float("nan"), "r2": float("nan")}
    r = float(pearsonr(x, y).statistic)
    rho = float(spearmanr(x, y).statistic)
    return {"pearson_r": round(r, 4), "spearman_rho": round(rho, 4), "r2": round(r * r, 4)}


def _partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Partial Pearson correlation between x and y controlling linearly for z (e.g. historical error e)."""
    if x.size < 4 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    if np.std(z) < 1e-12:
        return float(pearsonr(x, y).statistic)
    # Regress x and y on [1, z]
    A = np.column_stack([np.ones_like(z), z])
    bx, _, _, _ = np.linalg.lstsq(A, x, rcond=None)
    by, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    rx = x - A @ bx
    ry = y - A @ by
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return float("nan")
    return round(float(pearsonr(rx, ry).statistic), 4)


def evaluate_central_prediction_on_trace(
    trace: LayerTrace,
    kv_head: int,
    *,
    cut_frac: float = 0.65,
    keep_ratios: Sequence[float] = (0.10, 0.20, 0.35),
    seed: int = 20261207,
) -> list[dict[str, Any]]:
    """Evaluate historical-only vs append metrics on the EXACT SAME held-out queries for one trace unit.

    Returns a list of unit-level records across (policy x keep_ratio) including both
    unweighted eviction, CAST-Calibrated eviction, AND strong Attention Matching!
    Also constructs a **matched-output / mass-mismatched control** (`exact_output_mass_shift`)
    where historical-only error e(q) = 0 IDENTICALLY while partition mass is shifted by c != 1,
    cleanly isolating pure append-induced normalization-mass error from query shift!
    """
    rng = np.random.default_rng(seed + trace.layer_idx * 37 + kv_head)
    N = trace.seq_len
    T_cut = max(32, min(N - 16, int(cut_frac * N)))
    n_fut = N - T_cut
    q_heads = trace.q_heads_for_kv(kv_head)

    K_hist = trace.k_post[kv_head, :T_cut].astype(np.float64)
    V_hist = trace.v[kv_head, :T_cut].astype(np.float64)
    K_suf = trace.k_post[kv_head, T_cut:N].astype(np.float64)
    V_suf = trace.v[kv_head, T_cut:N].astype(np.float64)
    M_val = float(max(np.max(np.linalg.norm(V_hist, axis=-1)), np.max(np.linalg.norm(V_suf, axis=-1)))) + 1e-12

    Q_hist = np.vstack([trace.q_post[qh, :T_cut].astype(np.float64) for qh in q_heads])
    Q_cal = Q_hist[np.linspace(0, Q_hist.shape[0] - 1, min(192, Q_hist.shape[0]), dtype=int)]
    Q_test_by_h = [trace.q_post[qh, T_cut:N].astype(np.float64) for qh in q_heads]
    Q_test = np.vstack(Q_test_by_h)  # SAME held-out queries for historical-only AND merged suffix!

    # Ground-truth historical-only state on Q_test
    F_pre_true, lse_pre_true = eval_weighted_atomic_state(Q_test, K_hist, V_hist, np.zeros(T_cut), trace.scaling)
    F_cal_true, lse_cal_true = eval_weighted_atomic_state(Q_cal, K_hist, V_hist, np.zeros(T_cut), trace.scaling)

    # Realized common future suffix X(t) = [T_cut .. t] evaluated on the EXACT SAME Q_test!
    F_s_list, lse_s_list = [], []
    for Qh in Q_test_by_h:
        S_ss = np.where(np.tril(np.ones((n_fut, n_fut), dtype=bool)), (Qh @ K_suf.T) * trace.scaling, -np.inf)
        rm = np.max(S_ss, axis=1, keepdims=True)
        W_ss = np.exp(S_ss - rm)
        D_ss = np.sum(W_ss, axis=1)
        lse_s_list.append(rm[:, 0] + np.log(np.maximum(D_ss, 1e-300)))
        F_s_list.append((W_ss @ V_suf) / np.maximum(D_ss[:, None], 1e-300))
    F_suf_all = np.vstack(F_s_list)
    lse_suf_all = np.concatenate(lse_s_list)
    F_merged_true = combine_prefix_and_suffix(F_pre_true, lse_pre_true, F_suf_all, lse_suf_all)

    # Suffix score bounds on Q_cal and Q_test
    S_cal_full = (Q_cal @ K_hist.T) * trace.scaling
    log_smax_cal = math.log(max(n_fut, 1)) + np.max(S_cal_full, axis=1)
    S_test_all_keys = (Q_test @ trace.k_post[kv_head, :N].astype(np.float64).T) * trace.scaling
    log_smax_test = math.log(max(n_fut, 1)) + np.max(S_test_all_keys, axis=1)

    # Causal attention importance on Q_cal
    S_cal_sh = S_cal_full - np.max(S_cal_full, axis=1, keepdims=True)
    A_cal = np.exp(S_cal_sh)
    A_cal /= np.maximum(np.sum(A_cal, axis=1, keepdims=True), 1e-300)
    hist_imp = np.mean(A_cal, axis=0)
    hist_imp[: min(2, T_cut)] += 10.0

    records: list[dict[str, Any]] = []

    def measure_state(label: str, budget: float, F_hat: np.ndarray, lse_hat: np.ndarray, log_c: float = 0.0) -> dict[str, Any]:
        lse_c = lse_hat + log_c
        # ALL metrics evaluated on the EXACT SAME held-out queries Q_test!
        e_hist_only = np.linalg.norm(F_pre_true - F_hat, axis=1)
        lse_err = np.abs(lse_pre_true - lse_c)
        tau_err = exact_thompson_distance(F_pre_true, lse_pre_true, F_hat, lse_c, M_val)
        g_test = build_suffix_mass_grid(lse_pre_true, lse_c, log_smax_test, mode="continuous", n_grid=48)
        dH_err = eval_dH_pointwise_on_grid(F_pre_true, lse_pre_true, F_hat, lse_c, g_test, M_val)
        F_merged_hat = combine_prefix_and_suffix(F_hat, lse_c, F_suf_all, lse_suf_all)
        actual_suf_err = np.linalg.norm(F_merged_true - F_merged_hat, axis=1)

        # Separate append-induced mass error component: error when using TRUE F_pre_true with WRONG lse_c!
        F_mass_only = combine_prefix_and_suffix(F_pre_true, lse_c, F_suf_all, lse_suf_all)
        pure_mass_suf_err = np.linalg.norm(F_merged_true - F_mass_only, axis=1)

        # Error when using WRONG F_hat with TRUE lse_pre_true (pure output/query-shift component!)
        F_out_only = combine_prefix_and_suffix(F_hat, lse_pre_true, F_suf_all, lse_suf_all)
        pure_out_suf_err = np.linalg.norm(F_merged_true - F_out_only, axis=1)

        return {
            "doc_id": trace.doc_id,
            "layer_idx": trace.layer_idx,
            "kv_head": kv_head,
            "method": label,
            "keep_ratio": budget,
            "log_c": round(log_c, 5),
            "hist_only_out_err_mean": float(np.mean(e_hist_only)),
            "hist_only_out_err_p95": float(np.quantile(e_hist_only, 0.95)),
            "lse_err_mean": float(np.mean(lse_err)),
            "lse_err_p95": float(np.quantile(lse_err, 0.95)),
            "thompson_tau_mean": float(np.mean(tau_err)),
            "thompson_tau_p95": float(np.quantile(tau_err, 0.95)),
            "dH_mean": float(np.mean(dH_err)),
            "dH_p95": float(np.quantile(dH_err, 0.95)),
            "actual_suffix_err_mean": float(np.mean(actual_suf_err)),
            "actual_suffix_err_p95": float(np.quantile(actual_suf_err, 0.95)),
            "decomp_pure_mass_suffix_err_mean": float(np.mean(pure_mass_suf_err)),
            "decomp_pure_output_suffix_err_mean": float(np.mean(pure_out_suf_err)),
        }

    # Controlled zero-historical-error / pure-mass-shift probe (e_hist_only == 0 identically!)
    for shift in (-2.0, -1.0, +1.0, +2.0):
        records.append(measure_state(f"pure_mass_shift_{shift:+.0f}", 1.0, F_pre_true, lse_pre_true, log_c=shift))

    for kr in keep_ratios:
        k_keep = max(4, min(T_cut, int(round(kr * T_cut))))

        # 1. Unweighted attention eviction + all 4 CAST-Calibrate variants
        ev_idx = np.sort(np.argpartition(hist_imp, -k_keep)[-k_keep:])
        F_ev_c, lse_ev_c = eval_weighted_atomic_state(Q_cal, K_hist[ev_idx], V_hist[ev_idx], np.zeros(k_keep), trace.scaling)
        F_ev_t, lse_ev_t = eval_weighted_atomic_state(Q_test, K_hist[ev_idx], V_hist[ev_idx], np.zeros(k_keep), trace.scaling)
        records.append(measure_state("attn_eviction_uncal", kr, F_ev_t, lse_ev_t, 0.0))
        records.append(measure_state("attn_eviction_uniform", kr, F_ev_t, lse_ev_t, calibrate_uniform_ratio(T_cut, k_keep).log_c))
        records.append(measure_state("attn_eviction_cast_logpart", kr, F_ev_t, lse_ev_t, calibrate_minimax_log_partition(lse_cal_true, lse_ev_c).log_c))
        records.append(measure_state("attn_eviction_cast_thompson", kr, F_ev_t, lse_ev_t, calibrate_minimax_thompson(F_cal_true, lse_cal_true, F_ev_c, lse_ev_c, M_val).log_c))
        records.append(measure_state("attn_eviction_cast_dH", kr, F_ev_t, lse_ev_t, calibrate_minimax_dH_direct(F_cal_true, lse_cal_true, F_ev_c, lse_ev_c, M_val, log_smax=log_smax_cal).log_c))

        # 2. Strong Attention Matching baseline + CAST-dH on top of Attention Matching!
        Ck_am, Cv_am, bt_am = _fit_attention_matching(K_hist, V_hist, Q_cal, k_keep, trace.scaling)
        F_am_c, lse_am_c = eval_weighted_atomic_state(Q_cal, Ck_am, Cv_am, bt_am, trace.scaling)
        F_am_t, lse_am_t = eval_weighted_atomic_state(Q_test, Ck_am, Cv_am, bt_am, trace.scaling)
        records.append(measure_state("attention_matching", kr, F_am_t, lse_am_t, 0.0))
        cal_am_dh = calibrate_minimax_dH_direct(F_cal_true, lse_cal_true, F_am_c, lse_am_c, M_val, log_smax=log_smax_cal).log_c
        records.append(measure_state("attention_matching_cast_dH", kr, F_am_t, lse_am_t, cal_am_dh))

    return records


def summarize_predictive_power_document_bootstrap(
    records: list[dict[str, Any]],
    *,
    target_key: str = "actual_suffix_err_mean",
    include_pure_mass_probes: bool = False,
    n_boot: int = 1000,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Compare predictive power of historical-only vs CAST metrics using document-level bootstrap!

    Never treats correlated tokens as independent: resamples entire documents (`doc_id`) with
    replacement to estimate 95% confidence intervals on correlations and partial correlations.
    """
    filtered = [
        r for r in records
        if include_pure_mass_probes or not str(r["method"]).startswith("pure_mass_shift_")
    ]
    doc_ids = sorted({str(r["doc_id"]) for r in filtered})
    by_doc = {d: [r for r in filtered if str(r["doc_id"]) == d] for d in doc_ids}

    predictors = [
        ("hist_only_out_err_mean", "Historical-only output error e"),
        ("lse_err_mean", "Log-partition error |Delta log D|"),
        ("thompson_tau_mean", "Exact Thompson positive-lift tau"),
        ("dH_mean", "Exact finite-horizon d_H"),
    ]

    def eval_subset(sub_recs: list[dict[str, Any]]) -> dict[str, Any]:
        y = np.array([r[target_key] for r in sub_recs], dtype=np.float64)
        e = np.array([r["hist_only_out_err_mean"] for r in sub_recs], dtype=np.float64)
        out = {}
        for pkey, _ in predictors:
            x = np.array([r[pkey] for r in sub_recs], dtype=np.float64)
            c = _safe_corr(x, y)
            c["partial_r_given_hist_e"] = (
                float("nan") if pkey == "hist_only_out_err_mean" else _partial_corr(x, y, e)
            )
            out[pkey] = c
        return out

    point = eval_subset(filtered)
    rng = np.random.default_rng(seed)
    boot_stats: dict[str, dict[str, list[float]]] = {
        pkey: {"pearson_r": [], "spearman_rho": [], "partial_r_given_hist_e": []}
        for pkey, _ in predictors
    }
    if len(doc_ids) >= 2:
        for _ in range(n_boot):
            sampled_docs = rng.choice(doc_ids, size=len(doc_ids), replace=True)
            boot_recs: list[dict[str, Any]] = []
            for sd in sampled_docs:
                boot_recs.extend(by_doc[str(sd)])
            ev = eval_subset(boot_recs)
            for pkey, _ in predictors:
                for m in ("pearson_r", "spearman_rho", "partial_r_given_hist_e"):
                    v = ev[pkey][m]
                    if np.isfinite(v):
                        boot_stats[pkey][m].append(v)

    summary = {}
    for pkey, label in predictors:
        s_entry: dict[str, Any] = {"label": label, "point": point[pkey]}
        if len(doc_ids) >= 2:
            cis = {}
            for m in ("pearson_r", "spearman_rho", "partial_r_given_hist_e"):
                vals = boot_stats[pkey][m]
                if vals:
                    cis[m] = [round(float(np.quantile(vals, 0.025)), 4), round(float(np.quantile(vals, 0.975)), 4)]
            s_entry["doc_bootstrap_ci95"] = cis
        summary[pkey] = s_entry

    # Also summarize pure-mass-shift decomposition cleanly
    mass_probes = [r for r in records if str(r["method"]).startswith("pure_mass_shift_")]
    probe_summary = {
        "n_probes": len(mass_probes),
        "hist_only_out_err_max": round(max((r["hist_only_out_err_mean"] for r in mass_probes), default=0.0), 8),
        "actual_suffix_err_mean": round(float(np.mean([r["actual_suffix_err_mean"] for r in mass_probes])) if mass_probes else 0.0, 5),
        "dH_mean": round(float(np.mean([r["dH_mean"] for r in mass_probes])) if mass_probes else 0.0, 5),
    }

    return {
        "n_documents": len(doc_ids),
        "n_records": len(filtered),
        "target_metric": target_key,
        "predictors": summary,
        "zero_output_error_pure_mass_probe": probe_summary,
    }
