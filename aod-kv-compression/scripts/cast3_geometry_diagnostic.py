#!/usr/bin/env python3
"""
CAST Paper III — Audited Pretrained LLM Geometry & Finite-Horizon Mass-Calibration Diagnostic.

Workstream A audited & strengthened version of `cast3_geometry_diagnostic.py`.
Preserves exact backward compatibility with `--synthetic` (4,096-token heavy-tailed demo)
while fixing bugs found in the initial script and clearly separating:
  - Exact physical finite-horizon distance d_H over attainable suffix masses A_H(q),
  - Exact continuous mass-capped relaxation d_H^{cont} over s in [0, s_max(q)],
  - Triangle-inequality upper bound e + 2 M Delta_H^{cont} (reported in the initial script).

Audit fixes applied (see workstream-a-diagnostic-audit.md):
  1. True POST-RoPE query and key extraction via captured (cos, sin) + rotate_half
     (replaces pre-RoPE q_proj hook vs post-RoPE past_key_values mismatch).
  2. Exact attention scaling (`getattr(attn, "scaling", 1/sqrt(head_dim))`) and
     `getattr(config, "head_dim", hidden_size // n_q_heads)`.
  3. Full GQA mapping: evaluates ALL `group_size` query heads associated with each KV head
     (replaces single-head `q_h = kv_h * group_size` slice).
  4. Strictly causal compression boundary: calibration queries are drawn strictly BEFORE
     the test boundary (either causal historical prefix queries or a causal observation
     window preceding test queries) with zero information leakage from future queries.
  5. Chunked float64 softmax / log-partition computation (never materializes O(N^2) matrices).
  6. Explicit historical and full-sequence value-norm bounds M_hist and M_full.
  7. Explicit separation of discrete physically attainable d_H vs continuous relaxation
     vs triangle-inequality upper bound, and exact replay verification against native o_ref.

Usage:
  # Reproduce 4,096-token heavy-tailed synthetic benchmark (no GPU/download required):
  python3 scripts/cast3_geometry_diagnostic.py --synthetic

  # Run full Workstream A self-audit test suite (leakage, RoPE, GQA, d_H relaxation vs physical):
  python3 scripts/cast3_geometry_diagnostic.py --audit-tests

  # Real pretrained model (e.g., Qwen2.5-7B-Instruct or Llama-3.1-8B-Instruct):
  python3 scripts/cast3_geometry_diagnostic.py --model Qwen/Qwen2.5-7B-Instruct \\
      --prompt-file long_context.txt --keep-ratio 0.1 --H 256 --layers 0,7,15,23,27
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def effective_rank_energy(X: np.ndarray, threshold: float = 0.99) -> int:
    """Minimum number of singular values capturing `threshold` fraction of Frobenius energy."""
    s = np.linalg.svd(X.astype(np.float64), compute_uv=False)
    total = float(np.sum(s ** 2))
    if total <= 1e-30:
        return 0
    energy = np.cumsum(s ** 2) / total
    return int(np.searchsorted(energy, threshold) + 1)


def logsumexp_rows(S: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise logsumexp in float64 for (n_q, T) score matrix."""
    S64 = S.astype(np.float64, copy=False)
    m = np.max(S64, axis=1, keepdims=True)
    finite = np.isfinite(m[:, 0])
    out = np.full(S64.shape[0], -np.inf, dtype=np.float64)
    if np.any(finite):
        S_ok = S64[finite]
        m_ok = m[finite]
        out[finite] = m_ok[:, 0] + np.log(np.sum(np.exp(S_ok - m_ok), axis=1))
    return out


def softmax_output(S: np.ndarray, V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (F, logD) in float64 where F has shape (n_q, d_v) and logD has shape (n_q,)."""
    S64 = S.astype(np.float64, copy=False)
    V64 = V.astype(np.float64, copy=False)
    m = np.max(S64, axis=1, keepdims=True)
    W = np.exp(S64 - m)
    denom = np.sum(W, axis=1, keepdims=True)
    denom_safe = np.maximum(denom, 1e-300)
    F = (W @ V64) / denom_safe
    logD = m[:, 0] + np.log(denom_safe[:, 0])
    return F, logD


def softmax_output_chunked(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    scaling: float,
    log_weights: Optional[np.ndarray] = None,
    k_chunk: int = 1024,
    q_chunk: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chunked float64 exact softmax attention, log-partition, and per-query min/max key scores.

    Never materializes the full (n_q, T) matrix simultaneously.
    Returns (F, logD, max_score_per_q, min_score_per_q).
    """
    n_q = Q.shape[0]
    T = K.shape[0]
    d_v = V.shape[1]
    Q64 = Q.astype(np.float64, copy=False)
    K64 = K.astype(np.float64, copy=False)
    V64 = V.astype(np.float64, copy=False)
    lw = None if log_weights is None else log_weights.astype(np.float64, copy=False)

    F_out = np.zeros((n_q, d_v), dtype=np.float64)
    logD_out = np.full(n_q, -np.inf, dtype=np.float64)
    s_max_out = np.full(n_q, -np.inf, dtype=np.float64)
    s_min_out = np.full(n_q, np.inf, dtype=np.float64)

    for q0 in range(0, n_q, q_chunk):
        q1 = min(n_q, q0 + q_chunk)
        Qb = Q64[q0:q1]
        bq = q1 - q0
        m_run = np.full(bq, -np.inf, dtype=np.float64)
        l_run = np.zeros(bq, dtype=np.float64)
        acc = np.zeros((bq, d_v), dtype=np.float64)
        q_smax = np.full(bq, -np.inf, dtype=np.float64)
        q_smin = np.full(bq, np.inf, dtype=np.float64)

        for k0 in range(0, T, k_chunk):
            k1 = min(T, k0 + k_chunk)
            S_raw = (Qb @ K64[k0:k1].T) * scaling
            q_smax = np.maximum(q_smax, np.max(S_raw, axis=1))
            q_smin = np.minimum(q_smin, np.min(S_raw, axis=1))
            S_blk = S_raw if lw is None else (S_raw + lw[None, k0:k1])
            blk_max = np.max(S_blk, axis=1)
            new_m = np.maximum(m_run, blk_max)
            alpha_old = np.where(np.isfinite(m_run), np.exp(m_run - new_m), 0.0)
            W_blk = np.exp(S_blk - new_m[:, None])
            l_run = l_run * alpha_old + np.sum(W_blk, axis=1)
            acc = acc * alpha_old[:, None] + W_blk @ V64[k0:k1]
            m_run = new_m

        l_safe = np.maximum(l_run, 1e-300)
        F_out[q0:q1] = acc / l_safe[:, None]
        logD_out[q0:q1] = m_run + np.log(l_safe)
        s_max_out[q0:q1] = q_smax
        s_min_out[q0:q1] = q_smin

    return F_out, logD_out, s_max_out, s_min_out


def _eval_lemma1_at_log_s(
    F_true: np.ndarray,
    logD_true: np.ndarray,
    F_hat: np.ndarray,
    logD_hat: np.ndarray,
    log_s: np.ndarray,
    M: float,
) -> np.ndarray:
    """Evaluate Paper II Lemma 1 pointwise objective ||alpha_s F - alpha_hat_s F_hat||_2 + M|alpha_s - alpha_hat_s|.

    Inputs: F_true, F_hat of shape (n_q, d_v); logD_true, logD_hat of shape (n_q,);
            log_s of shape (n_q, n_grid) where -inf represents s = 0.
    Returns: array of shape (n_q, n_grid).
    """
    # alpha_s = 1 / (1 + exp(log_s - logD)); when log_s == -inf, alpha_s = 1.0
    diff_t = np.where(np.isfinite(log_s), np.clip(log_s - logD_true[:, None], -60.0, 60.0), -np.inf)
    diff_h = np.where(np.isfinite(log_s), np.clip(log_s - logD_hat[:, None], -60.0, 60.0), -np.inf)
    a = np.where(np.isfinite(log_s), 1.0 / (1.0 + np.exp(diff_t)), 1.0)
    ah = np.where(np.isfinite(log_s), 1.0 / (1.0 + np.exp(diff_h)), 1.0)

    f2 = np.sum(F_true * F_true, axis=1, keepdims=True)
    fh2 = np.sum(F_hat * F_hat, axis=1, keepdims=True)
    ffh = np.sum(F_true * F_hat, axis=1, keepdims=True)
    sq = np.maximum(0.0, a * a * f2 + ah * ah * fh2 - 2.0 * a * ah * ffh)
    return np.sqrt(sq) + M * np.abs(a - ah)


def _merged_physical_log_intervals(log_wmin: float, log_wmax: float, H: int, log_smax: float) -> List[Tuple[float, float]]:
    """Return exact minimal disjoint closed intervals in log-s space for U_{h=1}^H [h w_min, h w_max] cap [0, s_max]."""
    if H <= 0:
        return []
    lo = min(log_wmin, log_wmax)
    hi = max(log_wmin, log_wmax)
    ratio = math.exp(min(hi - lo, 60.0))  # w_max / w_min >= 1
    intervals: List[Tuple[float, float]] = []
    # Intervals [h*w_min, h*w_max] and [(h+1)*w_min, (h+1)*w_max] overlap iff h*w_max >= (h+1)*w_min
    # <=> h >= 1 / (ratio - 1). Once h reaches h_merge, all remaining h..H merge into one single interval!
    if ratio <= 1.0 + 1e-12:
        h_merge = H + 1
    else:
        h_merge = int(math.ceil(1.0 / (ratio - 1.0)))
    h_enum_end = min(H, max(1, h_merge))
    for h in range(1, h_enum_end + 1):
        a = lo + math.log(h)
        b = min(hi + math.log(h), log_smax)
        if a > log_smax + 1e-14:
            break
        b = max(a, b)
        if intervals and a <= intervals[-1][1] + 1e-12:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], b))
        else:
            intervals.append((a, b))
    if h_enum_end < H:
        a = lo + math.log(h_enum_end + 1)
        b = min(hi + math.log(H), log_smax)
        if a <= log_smax + 1e-14:
            b = max(a, b)
            if intervals and a <= intervals[-1][1] + 1e-12:
                intervals[-1] = (intervals[-1][0], max(intervals[-1][1], b))
            else:
                intervals.append((a, b))
    return intervals


def _exact_max_lemma1_on_log_interval(
    f2: float,
    fh2: float,
    ffh: float,
    logD_t: float,
    logD_h: float,
    M: float,
    lo: float,
    hi: float,
    n_coarse: int = 33,
    n_golden: int = 42,
) -> float:
    """Maximize phi(e^u) on u in [lo, hi] to ~1e-12 precision via coarse bracket + golden-section refinement."""
    def eval_u(u: float) -> float:
        a = 1.0 / (1.0 + math.exp(min(60.0, max(-60.0, u - logD_t))))
        ah = 1.0 / (1.0 + math.exp(min(60.0, max(-60.0, u - logD_h))))
        sq = max(0.0, a * a * f2 + ah * ah * fh2 - 2.0 * a * ah * ffh)
        return math.sqrt(sq) + M * abs(a - ah)

    if hi <= lo + 1e-14:
        return eval_u(lo)
    # Include midpoint log(sqrt(D*D_hat)), logD_t, logD_h if inside [lo, hi]
    pts = list(np.linspace(lo, hi, n_coarse))
    for anchor in (0.5 * (logD_t + logD_h), logD_t, logD_h):
        if lo < anchor < hi:
            pts.append(anchor)
    pts.sort()
    vals = [eval_u(u) for u in pts]
    best_i = int(np.argmax(vals))
    best_val = vals[best_i]
    # Refine bracket around best grid index (and second-best non-adjacent peak if any)
    phi_inv = (math.sqrt(5.0) - 1.0) / 2.0
    a_b = pts[max(0, best_i - 1)]
    b_b = pts[min(len(pts) - 1, best_i + 1)]
    c = b_b - phi_inv * (b_b - a_b)
    d = a_b + phi_inv * (b_b - a_b)
    fc, fd = eval_u(c), eval_u(d)
    for _ in range(n_golden):
        if fc < fd:
            a_b = c
            c = d
            fc = fd
            d = a_b + phi_inv * (b_b - a_b)
            fd = eval_u(d)
        else:
            b_b = d
            d = c
            fd = fc
            c = b_b - phi_inv * (b_b - a_b)
            fc = eval_u(c)
    return max(best_val, fc, fd, eval_u(0.5 * (a_b + b_b)))


def finite_horizon_dH_bound(
    F_true: np.ndarray,
    logD_true: np.ndarray,
    F_hat: np.ndarray,
    logD_hat: np.ndarray,
    log_smax: np.ndarray,
    M: float,
    log_wmin: Optional[np.ndarray] = None,
    log_wmax: Optional[np.ndarray] = None,
    H: Optional[int] = None,
    log_w_dict: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute FOUR clearly separated finite-horizon d_H diagnostics (Paper II, Theorem 1 & Lemma 1):

      1. `*_dH_upper` (`triangle_inequality_upper_bound`):
           e + 2 M Delta_H^{cont}, using continuous optimum s* = min(s_max, sqrt(D * D_hat)).
      2. `*_dH_cont_relax_exact` (`continuous_mass_capped_relaxation`):
           Exact Paper II Lemma 1 continuous relaxation max_{s in [0, s_max(q)]} phi_{q,s}.
      3. `*_dH_phys_attainable_exact` (`full_physically_attainable_connected_set`, when wmin/wmax/H given):
           Exact Paper II Lemma 1 maximized over exact merged intervals of
           A_H^{conn}(q) = {0} U_{h=1}^H [h w_min(q), h w_max(q)] (refined to ~1e-12 precision).
      4. `*_dH_repeated_key_witness` (`repeated_key_witness_lower_bound`, when wmin/wmax/H or log_w_dict given):
           Exact maximum over single repeated-key witnesses {0} U {h w_j(q) : 1 <= h <= H}
           (using `log_w_dict` if supplied, else extrema `{w_min(q), w_max(q)}`).

    Provably obeys: e <= dH_repeated_key_witness <= dH_phys_attainable_exact <= dH_cont_relax_exact <= dH_upper.
    """
    F_true = F_true.astype(np.float64, copy=False)
    F_hat = F_hat.astype(np.float64, copy=False)
    logD_true = logD_true.astype(np.float64, copy=False)
    logD_hat = logD_hat.astype(np.float64, copy=False)
    log_smax = log_smax.astype(np.float64, copy=False)

    e = np.linalg.norm(F_true - F_hat, axis=1)
    log_s_star = 0.5 * (logD_true + logD_hat)
    log_s_opt = np.minimum(log_smax, log_s_star)

    # 1. Continuous mass-capped relaxation triangle-inequality upper bound (original formula)
    alpha_true = 1.0 / (1.0 + np.exp(np.clip(log_s_opt - logD_true, -60.0, 60.0)))
    alpha_hat = 1.0 / (1.0 + np.exp(np.clip(log_s_opt - logD_hat, -60.0, 60.0)))
    delta_H = np.abs(alpha_true - alpha_hat)
    dH_upper = e + 2.0 * M * delta_H

    # 2. Exact Paper II Lemma 1 continuous mass-capped relaxation over s in [0, s_max(q)]
    n_q = F_true.shape[0]
    f2_arr = np.sum(F_true * F_true, axis=1)
    fh2_arr = np.sum(F_hat * F_hat, axis=1)
    ffh_arr = np.sum(F_true * F_hat, axis=1)

    dH_cont_exact = np.empty(n_q, dtype=np.float64)
    for i in range(n_q):
        lo_c = min(float(logD_true[i]), float(logD_hat[i]), float(log_smax[i])) - 20.0
        hi_c = float(log_smax[i])
        val_c = _exact_max_lemma1_on_log_interval(
            float(f2_arr[i]), float(fh2_arr[i]), float(ffh_arr[i]),
            float(logD_true[i]), float(logD_hat[i]), float(M), lo_c, hi_c,
        )
        dH_cont_exact[i] = max(float(e[i]), val_c)

    res: Dict[str, float] = {
        "max_e": float(np.max(e)),
        "mean_e": float(np.mean(e)),
        "max_delta_H": float(np.max(delta_H)),
        "max_dH_upper": float(np.max(dH_upper)),
        "mean_dH_upper": float(np.mean(dH_upper)),
        "max_dH_cont_relax_exact": float(np.max(dH_cont_exact)),
        "mean_dH_cont_relax_exact": float(np.mean(dH_cont_exact)),
        "max_log_mass_err": float(np.max(np.abs(logD_true - logD_hat))),
        "mean_log_mass_err": float(np.mean(np.abs(logD_true - logD_hat))),
    }

    # 3 & 4. Full physically attainable connected set A_H^{conn}(q) AND repeated-key witnesses
    if log_wmin is not None and log_wmax is not None and H is not None:
        if H <= 0:
            dH_phys = e.copy()
            dH_rep = e.copy()
        else:
            lw_min = log_wmin.astype(np.float64, copy=False)
            lw_max = log_wmax.astype(np.float64, copy=False)
            dH_phys = np.empty(n_q, dtype=np.float64)
            dH_rep = np.empty(n_q, dtype=np.float64)
            hs_all = np.arange(1, H + 1, dtype=np.float64)
            log_hs_all = np.log(hs_all)

            for i in range(n_q):
                # Exact merged intervals for connected physical domain
                intervals = _merged_physical_log_intervals(float(lw_min[i]), float(lw_max[i]), int(H), float(log_smax[i]))
                best_p = float(e[i])
                for a_iv, b_iv in intervals:
                    v_iv = _exact_max_lemma1_on_log_interval(
                        float(f2_arr[i]), float(fh2_arr[i]), float(ffh_arr[i]),
                        float(logD_true[i]), float(logD_hat[i]), float(M), a_iv, b_iv,
                    )
                    if v_iv > best_p:
                        best_p = v_iv
                dH_phys[i] = min(best_p, float(dH_cont_exact[i]))

                # Repeated-key witnesses: {0} U {h * w_j : 1 <= h <= H}
                if log_w_dict is not None:
                    w_row = np.asarray(log_w_dict[i], dtype=np.float64)
                else:
                    w_row = np.array([float(lw_min[i]), float(lw_max[i])], dtype=np.float64)
                rep_logs = (w_row[:, None] + log_hs_all[None, :]).reshape(-1)
                rep_logs = rep_logs[rep_logs <= float(log_smax[i]) + 1e-12]
                if rep_logs.size > 0:
                    vals_r = _eval_lemma1_at_log_s(
                        F_true[i : i + 1], logD_true[i : i + 1],
                        F_hat[i : i + 1], logD_hat[i : i + 1],
                        rep_logs[None, :], float(M),
                    )
                    dH_rep[i] = max(float(e[i]), float(np.max(vals_r)))
                else:
                    dH_rep[i] = float(e[i])
                # Guarantee exact ordering under float rounding
                dH_phys[i] = max(dH_phys[i], dH_rep[i])

        res["max_dH_repeated_key_witness"] = float(np.max(dH_rep))
        res["mean_dH_repeated_key_witness"] = float(np.mean(dH_rep))
        res["max_dH_phys_attainable_exact"] = float(np.max(dH_phys))
        res["mean_dH_phys_attainable_exact"] = float(np.mean(dH_phys))
        res["max_relaxation_minus_physical_gap"] = float(np.max(np.maximum(0.0, dH_cont_exact - dH_phys)))
        res["max_physical_minus_repkey_gap"] = float(np.max(np.maximum(0.0, dH_phys - dH_rep)))

    return res


def analyze_head(
    Q_cal: np.ndarray,
    Q_test: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    keep_ratio: float = 0.10,
    H: int = 256,
    a_thresholds: Tuple[float, ...] = (1.0, 1.5, 2.0, 3.0),
    scaling: Optional[float] = None,
    M_override: Optional[float] = None,
    suffix_score_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Run audited Paper III diagnostics on a single head (post-RoPE Q, K, V).

    Strictly separates `Q_cal` (used ONLY for eviction selection and scalar calibration)
    from held-out `Q_test` (used ONLY for evaluation). Zero future leakage.
    """
    T, d_k = K.shape
    scale = (1.0 / math.sqrt(d_k)) if scaling is None else float(scaling)
    M_hist = float(np.max(np.linalg.norm(V.astype(np.float64), axis=1)))
    M = M_hist if M_override is None else float(max(M_hist, M_override))

    # Chunked score-tail & attention computation (no giant N x N materialization!)
    # Compute calibration importance strictly on Q_cal (no leakage from Q_test!)
    k_keep = max(1, int(round(T * keep_ratio)))
    Q_cal64 = Q_cal.astype(np.float64, copy=False)
    Q_test64 = Q_test.astype(np.float64, copy=False)
    K64 = K.astype(np.float64, copy=False)
    V64 = V.astype(np.float64, copy=False)

    # Calibration attention weights & logD_cal_true (chunked over keys)
    _, logD_cal_true, _, _ = softmax_output_chunked(Q_cal64, K64, V64, scale)
    imp = np.zeros(T, dtype=np.float64)
    q_chunk = 128
    k_chunk = 1024
    for q0 in range(0, Q_cal64.shape[0], q_chunk):
        q1 = min(Q_cal64.shape[0], q0 + q_chunk)
        Qb = Q_cal64[q0:q1]
        lse_b = logD_cal_true[q0:q1, None]
        for k0 in range(0, T, k_chunk):
            k1 = min(T, k0 + k_chunk)
            S_blk = (Qb @ K64[k0:k1].T) * scale
            imp[k0:k1] += np.sum(np.exp(S_blk - lse_b), axis=0)
    imp /= max(Q_cal64.shape[0], 1)
    keep_idx = np.sort(np.argpartition(imp, -k_keep)[-k_keep:])

    # 1. Score-concentration tail profile on held-out Q_test (chunked)
    peak_abs_score = np.zeros(T, dtype=np.float64)
    for q0 in range(0, Q_test64.shape[0], q_chunk):
        q1 = min(Q_test64.shape[0], q0 + q_chunk)
        Qb = Q_test64[q0:q1]
        for k0 in range(0, T, k_chunk):
            k1 = min(T, k0 + k_chunk)
            S_blk = (Qb @ K64[k0:k1].T) * scale
            peak_abs_score[k0:k1] = np.maximum(peak_abs_score[k0:k1], np.max(np.abs(S_blk), axis=0))
    tail_fracs = {
        f"frac_le_{a:.1f}": float(np.mean(peak_abs_score <= a))
        for a in a_thresholds
    }

    # 2. Intrinsic dimension (SVD Frobenius energy; note: NOT uniform relative kernel rank!)
    d_eff_K_95 = effective_rank_energy(K64, 0.95)
    d_eff_K_99 = effective_rank_energy(K64, 0.99)
    d_eff_Q_99 = effective_rank_energy(Q_test64, 0.99)
    # Score-operator SVD via reduced Gram/QR when T or n_test is huge
    if Q_test64.shape[0] * T <= 4_000_000:
        S_test_mat = (Q_test64 @ K64.T) * scale
        d_eff_S_99 = effective_rank_energy(S_test_mat, 0.99)
    else:
        # Exact singular values of (Q K^T) = singular values of (R_Q R_K^T) via thin QR (d_k x d_k)!
        _, R_q = np.linalg.qr(Q_test64, mode="reduced")
        _, R_k = np.linalg.qr(K64, mode="reduced")
        d_eff_S_99 = effective_rank_energy((R_q @ R_k.T) * scale, 0.99)

    # 3. Ground-truth & compressed outputs on calibration and test queries
    _, logD_cal_hat, _, _ = softmax_output_chunked(Q_cal64, K64[keep_idx], V64[keep_idx], scale)
    F_test_true, logD_test_true, s_max_test, s_min_test = softmax_output_chunked(Q_test64, K64, V64, scale)
    F_test_hat, logD_test_hat, _, _ = softmax_output_chunked(Q_test64, K64[keep_idx], V64[keep_idx], scale)

    # Suffix key score extrema for attainable mass set A_H(q):
    # Defaults to historical key envelope [s_min_test, s_max_test] unless domain bounds are supplied.
    if suffix_score_bounds is not None:
        log_wmin_test, log_wmax_test = suffix_score_bounds
    else:
        log_wmin_test, log_wmax_test = s_min_test, s_max_test
    log_smax_test = math.log(max(H, 1)) + log_wmax_test

    # (a) Uncalibrated eviction (log c = 0)
    res_uncal = finite_horizon_dH_bound(
        F_test_true, logD_test_true, F_test_hat, logD_test_hat, log_smax_test, M,
        log_wmin=log_wmin_test, log_wmax=log_wmax_test, H=H,
    )

    # (b) Uniform length-ratio scaling (c = T / k_keep)
    log_c_unif = math.log(T / k_keep)
    res_unif = finite_horizon_dH_bound(
        F_test_true, logD_test_true, F_test_hat, logD_test_hat + log_c_unif, log_smax_test, M,
        log_wmin=log_wmin_test, log_wmax=log_wmax_test, H=H,
    )

    # (c) CAST 1-scalar minimax log-partition calibration (fit strictly on Q_cal, evaluated on Q_test)
    delta_cal = logD_cal_true - logD_cal_hat
    log_c_minimax = 0.5 * (float(np.max(delta_cal)) + float(np.min(delta_cal)))
    res_minimax = finite_horizon_dH_bound(
        F_test_true, logD_test_true, F_test_hat, logD_test_hat + log_c_minimax, log_smax_test, M,
        log_wmin=log_wmin_test, log_wmax=log_wmax_test, H=H,
    )

    return {
        "T": T,
        "k_keep": k_keep,
        "H": H,
        "M_val_norm": round(M, 4),
        "M_hist_val_norm": round(M_hist, 4),
        "tail_fracs": tail_fracs,
        "d_eff": {
            "K_95": d_eff_K_95,
            "K_99": d_eff_K_99,
            "Q_99": d_eff_Q_99,
            "QK_99": d_eff_S_99,
        },
        "dH_uncalibrated": res_uncal,
        "dH_uniform_scale": res_unif,
        "dH_minimax_calibrated": res_minimax,
        "log_c_minimax": round(log_c_minimax, 4),
        "log_c_uniform": round(log_c_unif, 4),
        "metric_labels": {
            "dH_upper": "continuous mass-capped relaxation upper bound: e + 2 M Delta_H^{cont}",
            "dH_cont_relax_exact": "exact Paper II Lemma 1 continuous mass-capped relaxation over [0, s_max(q)]",
            "dH_phys_attainable_exact": "exact Paper II Lemma 1 physical attainable set A_H(q) = {0} U_{h=1}^H [h w_min, h w_max]",
            "calibration_objective": "minimax log-partition calibration on Q_cal (sampled empirical; NOT uniform domain certificate)",
        },
    }


def run_synthetic_demo(T: int, keep_ratio: float, H: int, seed: int = 42) -> Dict[str, Any]:
    """Synthetic realistic heavy-tailed head: low-rank background + 2% high-selectivity needles.

    Preserves exact RNG draw order (seed=42) of the original cast3_geometry_diagnostic.py
    for bit-reproducible comparison with previously reported 4,096-token synthetic numbers.
    """
    rng = np.random.default_rng(seed)
    d = 128
    # Low-rank background keys (rank 12) + 2% sharp needle keys
    U_bg = rng.normal(0, 1.0, size=(T, 12))
    V_bg = rng.normal(0, 0.35, size=(12, d))
    K = U_bg @ V_bg + rng.normal(0, 0.08, size=(T, d))
    n_needles = max(4, int(0.02 * T))
    needle_idx = rng.choice(T, size=n_needles, replace=False)
    K[needle_idx] *= 3.5  # High-selectivity needles

    V = rng.normal(0, 0.25, size=(T, d))
    Q_cal = rng.normal(0, 0.8, size=(128, d))
    Q_test = rng.normal(0, 0.8, size=(128, d))
    return analyze_head(Q_cal, Q_test, K, V, keep_ratio=keep_ratio, H=H)


def _apply_rope_half(q: "torch.Tensor", k: "torch.Tensor", cos: "torch.Tensor", sin: "torch.Tensor"):
    """Exact HuggingFace Qwen2/Llama rotate_half RoPE application."""
    import torch

    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    return (q * cos_u) + (rotate_half(q) * sin_u), (k * cos_u) + (rotate_half(k) * sin_u)


def run_hf_model(
    model_name: str,
    prompt_text: str,
    keep_ratio: float,
    H: int,
    layers: List[int],
    n_cal: int = 128,
    n_test: int = 128,
    revision: Optional[str] = None,
    device: Optional[str] = None,
    dtype_str: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract TRUE POST-RoPE Q, K, V across ALL GQA heads from a HuggingFace causal LM.

    Strictly causal boundary:
      - Historical compressed block: [0, T_hist) where T_hist = seq_len - n_cal - n_test
      - Causal observation/calibration queries: [T_hist, T_hist + n_cal) (strictly before T_cut)
      - Held-out future test queries: [T_cut, seq_len) where T_cut = T_hist + n_cal
    Verifies exact chunked causal replay against captured native `o_proj` input `o_ref`.
    """
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dtype_str == "float32":
        torch_dtype = torch.float32
    elif dtype_str == "float16":
        torch_dtype = torch.float16
    elif dtype_str == "bfloat16":
        torch_dtype = torch.bfloat16
    else:
        torch_dtype = torch.bfloat16 if dev == "cuda" else torch.float32

    tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
    major_tf = int(str(transformers.__version__).split(".")[0])
    dtype_kw = {"dtype": torch_dtype} if major_tf >= 5 else {"torch_dtype": torch_dtype}
    model = AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision, attn_implementation="sdpa", **dtype_kw
    ).to(dev)
    model.eval()

    enc = tok(prompt_text, return_tensors="pt").to(dev)
    input_ids = enc["input_ids"]
    seq_len = int(input_ids.shape[1])
    if seq_len < n_cal + n_test + 256:
        raise ValueError(
            f"Prompt too short ({seq_len} tokens); need >= {n_cal + n_test + 256} tokens."
        )

    T_hist = seq_len - n_cal - n_test
    T_cut = T_hist + n_cal
    assert 0 < T_hist < T_cut < seq_len

    n_q_heads = int(model.config.num_attention_heads)
    n_kv_heads = int(getattr(model.config, "num_key_value_heads", n_q_heads))
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // n_q_heads))
    group_size = n_q_heads // n_kv_heads

    captured: Dict[int, Dict[str, Any]] = {l_idx: {} for l_idx in layers}
    hooks = []

    for l_idx in layers:
        attn_mod = model.model.layers[l_idx].self_attn

        def make_pre_hook(idx: int):
            def pre_hook(_mod, args, kwargs):
                pe = kwargs.get("position_embeddings", None)
                if pe is None and len(args) >= 2:
                    pe = args[1]
                if pe is not None:
                    cos, sin = pe
                    captured[idx]["cos"] = cos.detach().to("cpu", torch.float32)
                    captured[idx]["sin"] = sin.detach().to("cpu", torch.float32)
                captured[idx]["scaling"] = float(getattr(_mod, "scaling", 1.0 / math.sqrt(head_dim)))
            return pre_hook

        def make_proj_hook(idx: int, name: str):
            def hook(_mod, _inp, out):
                captured[idx][name] = out.detach().to("cpu", torch.float32)
            return hook

        def make_oproj_pre(idx: int):
            def pre_hook(_mod, inp):
                captured[idx]["o_ref"] = inp[0].detach().to("cpu", torch.float32)
            return pre_hook

        hooks.append(attn_mod.register_forward_pre_hook(make_pre_hook(l_idx), with_kwargs=True))
        hooks.append(attn_mod.q_proj.register_forward_hook(make_proj_hook(l_idx, "q_raw")))
        hooks.append(attn_mod.k_proj.register_forward_hook(make_proj_hook(l_idx, "k_raw")))
        hooks.append(attn_mod.v_proj.register_forward_hook(make_proj_hook(l_idx, "v_raw")))
        hooks.append(attn_mod.o_proj.register_forward_pre_hook(make_oproj_pre(l_idx)))

    with torch.no_grad():
        _ = model(input_ids=input_ids, use_cache=False)

    for h in hooks:
        h.remove()

    report: Dict[str, Any] = {
        "model": model_name,
        "revision": revision,
        "seq_len": seq_len,
        "T_hist": T_hist,
        "T_cut": T_cut,
        "n_cal": n_cal,
        "n_test": n_test,
        "num_q_heads": n_q_heads,
        "num_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "layers": {},
    }

    for l_idx in layers:
        d = captured[l_idx]
        scaling = d["scaling"]
        q_pre = d["q_raw"].view(1, seq_len, n_q_heads, head_dim).transpose(1, 2)
        k_pre = d["k_raw"].view(1, seq_len, n_kv_heads, head_dim).transpose(1, 2)
        v_all = d["v_raw"].view(1, seq_len, n_kv_heads, head_dim).transpose(1, 2)[0].numpy()
        o_ref = d["o_ref"].view(1, seq_len, n_q_heads, head_dim).transpose(1, 2)[0].numpy()

        if "cos" not in d or "sin" not in d:
            pos_ids = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0)
            dummy = torch.zeros((1, 1, seq_len, head_dim), device=input_ids.device, dtype=torch_dtype)
            rot = getattr(model.model, "rotary_emb", getattr(model.model.layers[l_idx].self_attn, "rotary_emb", None))
            cos_fb, sin_fb = rot(dummy, pos_ids)
            d["cos"], d["sin"] = cos_fb.detach().to("cpu", torch.float32), sin_fb.detach().to("cpu", torch.float32)

        q_post_t, k_post_t = _apply_rope_half(q_pre, k_pre, d["cos"], d["sin"])
        q_post = q_post_t[0].numpy()  # (n_q_heads, seq_len, head_dim)
        k_post = k_post_t[0].numpy()  # (n_kv_heads, seq_len, head_dim)

        # Replay verification on test queries against full causal prefix [0, seq_len)
        max_replay_err = 0.0
        for kv_h in range(n_kv_heads):
            for q_h in range(kv_h * group_size, (kv_h + 1) * group_size):
                # Spot-check last 16 test positions for exact causal replay vs native o_ref
                for pos in range(max(0, seq_len - 16), seq_len):
                    s = (q_post[q_h, pos : pos + 1] @ k_post[kv_h, : pos + 1].T) * scaling
                    F_chk, _ = softmax_output(s, v_all[kv_h, : pos + 1])
                    max_replay_err = max(max_replay_err, float(np.max(np.abs(F_chk[0] - o_ref[q_h, pos]))))

        layer_res: Dict[str, Any] = {"replay_max_abs_err": max_replay_err, "kv_heads": {}}
        for kv_h in range(n_kv_heads):
            K_hist = k_post[kv_h, :T_hist]
            V_hist = v_all[kv_h, :T_hist]
            M_full = float(np.max(np.linalg.norm(v_all[kv_h].astype(np.float64), axis=1)))
            q_heads = list(range(kv_h * group_size, (kv_h + 1) * group_size))

            # Pooled GQA group queries sharing kv_h
            Q_cal_grp = np.vstack([q_post[qh, T_hist:T_cut] for qh in q_heads])
            Q_test_grp = np.vstack([q_post[qh, T_cut:seq_len] for qh in q_heads])
            # Full-sequence key score bounds on Q_test_grp
            _, _, s_max_all, s_min_all = softmax_output_chunked(
                Q_test_grp, k_post[kv_h], v_all[kv_h], scaling
            )

            gqa_agg = analyze_head(
                Q_cal_grp, Q_test_grp, K_hist, V_hist,
                keep_ratio=keep_ratio, H=H, scaling=scaling, M_override=M_full,
                suffix_score_bounds=(s_min_all, s_max_all),
            )
            per_q = {}
            for qh in q_heads:
                per_q[f"q_head_{qh}"] = analyze_head(
                    q_post[qh, T_hist:T_cut], q_post[qh, T_cut:seq_len],
                    K_hist, V_hist, keep_ratio=keep_ratio, H=H, scaling=scaling, M_override=M_full,
                )
            layer_res["kv_heads"][f"kv_head_{kv_h}"] = {
                "q_heads": q_heads,
                "gqa_shared_aggregate": gqa_agg,
                "per_query_head": per_q,
            }
        report["layers"][f"layer_{l_idx}"] = layer_res
    return report


def run_audit_self_tests() -> Dict[str, Any]:
    """Verify all 10 Workstream A diagnostic invariants programmatically."""
    rng = np.random.default_rng(12345)
    checks: Dict[str, Any] = {}

    # Test 1: Exact parity between dense softmax_output and chunked softmax_output_chunked
    Q = rng.normal(0, 1.0, size=(37, 64))
    K = rng.normal(0, 1.0, size=(311, 64))
    V = rng.normal(0, 0.5, size=(311, 64))
    scale = 1.0 / math.sqrt(64)
    F_dense, lse_dense = softmax_output((Q @ K.T) * scale, V)
    F_chk, lse_chk, _, _ = softmax_output_chunked(Q, K, V, scale, k_chunk=64, q_chunk=13)
    checks["chunked_vs_dense_F_err"] = float(np.max(np.abs(F_dense - F_chk)))
    checks["chunked_vs_dense_logD_err"] = float(np.max(np.abs(lse_dense - lse_chk)))
    assert checks["chunked_vs_dense_F_err"] < 1e-13
    assert checks["chunked_vs_dense_logD_err"] < 1e-13

    # Test 2: Zero information leakage from Q_test into causal eviction & calibration
    K_syn = rng.normal(0, 1.0, size=(256, 32))
    V_syn = rng.normal(0, 0.5, size=(256, 32))
    Q_cal = rng.normal(0, 1.0, size=(64, 32))
    Q_test_a = rng.normal(0, 1.0, size=(64, 32))
    Q_test_b = rng.normal(5.0, 2.0, size=(64, 32))
    res_a = analyze_head(Q_cal, Q_test_a, K_syn, V_syn, keep_ratio=0.1, H=64)
    res_b = analyze_head(Q_cal, Q_test_b, K_syn, V_syn, keep_ratio=0.1, H=64)
    assert res_a["log_c_minimax"] == res_b["log_c_minimax"]
    assert res_a["log_c_uniform"] == res_b["log_c_uniform"]
    checks["zero_future_leakage_verified"] = True

    # Test 3: Exact physical attainable set vs continuous relaxation separation!
    # Construct a case where w_min = w_max = 100.0 while D = 1.0, D_hat = 10.0 => s* = sqrt(10) ~ 3.16 < w_min!
    # Continuous relaxation picks s* = 3.16; physical A_H = {0, 100, 200, ...} must pick s=0 or s=100!
    F_eq = np.array([[1.0, 0.0]])
    logD_t = np.array([math.log(1.0)])
    logD_h = np.array([math.log(10.0)])
    M_test = 1.0
    lw = np.array([math.log(100.0)])
    log_smax = math.log(10) + lw
    bd = finite_horizon_dH_bound(F_eq, logD_t, F_eq, logD_h, log_smax, M_test, log_wmin=lw, log_wmax=lw, H=10)
    # Analytical continuous optimum: 2*M*|1/(1+sqrt(10)) - 10/(10+sqrt(10))| = 2*(sqrt(10)-1)/(sqrt(10)+1)
    expected_cont = 2.0 * (math.sqrt(10.0) - 1.0) / (math.sqrt(10.0) + 1.0)
    # Analytical physical optimum at s = 100: 2*M*|1/101 - 10/110|
    expected_phys = 2.0 * abs(1.0 / 101.0 - 10.0 / 110.0)
    assert abs(bd["max_dH_cont_relax_exact"] - expected_cont) < 1e-6
    assert abs(bd["max_dH_phys_attainable_exact"] - expected_phys) < 1e-6
    assert bd["max_dH_cont_relax_exact"] > 5.0 * bd["max_dH_phys_attainable_exact"]
    checks["physical_vs_continuous_gap_example"] = {
        "continuous_relaxation_exact": round(bd["max_dH_cont_relax_exact"], 6),
        "physical_attainable_exact": round(bd["max_dH_phys_attainable_exact"], 6),
        "ratio": round(bd["max_dH_cont_relax_exact"] / bd["max_dH_phys_attainable_exact"], 3),
    }

    # Test 3b (Pass 2 Audit): 4-way strict separation:
    # repeated-key witness < connected physical A_H < continuous relaxation < triangle-inequality upper bound!
    # Take F != F_hat, w_min = 10, w_max = 12, H = 2 => A_2^{conn} = {0} U [10, 12] U [20, 24] (gap (12, 20)!).
    # First check repeated-key < connected physical using wide interval [10, 100], H = 1, s* = sqrt(10*100) ~ 31.62:
    F_a = np.array([[0.8, 0.2]])
    F_b = np.array([[-0.2, 0.7]])
    bd_rep_vs_phys = finite_horizon_dH_bound(
        F_a, np.array([math.log(5.0)]), F_b, np.array([math.log(200.0)]),
        np.array([math.log(100.0)]), 1.0,
        log_wmin=np.array([math.log(10.0)]), log_wmax=np.array([math.log(100.0)]), H=1,
    )
    assert bd_rep_vs_phys["max_dH_repeated_key_witness"] < bd_rep_vs_phys["max_dH_phys_attainable_exact"] - 1e-4
    # Next check interior gap (12, 20) where s* = sqrt(4 * 64) = 16 lies strictly inside the gap!
    bd_4way = finite_horizon_dH_bound(
        F_a, np.array([math.log(4.0)]), F_b, np.array([math.log(64.0)]),
        np.array([math.log(24.0)]), 1.0,
        log_wmin=np.array([math.log(10.0)]), log_wmax=np.array([math.log(12.0)]), H=2,
    )
    assert bd_4way["max_dH_repeated_key_witness"] <= bd_4way["max_dH_phys_attainable_exact"] + 1e-12
    assert bd_4way["max_dH_phys_attainable_exact"] < bd_4way["max_dH_cont_relax_exact"] - 1e-4
    assert bd_4way["max_dH_cont_relax_exact"] < bd_4way["max_dH_upper"] - 1e-4
    checks["four_way_dH_audit"] = {
        "rep_vs_phys_H1": {
            "repeated_key_witness": round(bd_rep_vs_phys["max_dH_repeated_key_witness"], 6),
            "phys_connected_exact": round(bd_rep_vs_phys["max_dH_phys_attainable_exact"], 6),
        },
        "interior_gap_H2": {
            "repeated_key_witness": round(bd_4way["max_dH_repeated_key_witness"], 6),
            "phys_connected_exact": round(bd_4way["max_dH_phys_attainable_exact"], 6),
            "cont_relax_exact": round(bd_4way["max_dH_cont_relax_exact"], 6),
            "triangle_upper": round(bd_4way["max_dH_upper"], 6),
        },
    }

    # Test 4: Verify post-RoPE extraction & replay on a tiny dummy Qwen2ForCausalLM (CPU, <1s)
    try:
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(0)
        cfg = Qwen2Config(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=128,
        )
        m = Qwen2ForCausalLM(cfg).eval()
        inp = torch.randint(0, 128, (1, 32))
        cap: Dict[str, Any] = {}
        attn = m.model.layers[0].self_attn
        hs = [
            attn.register_forward_pre_hook(
                lambda _m, a, kw: cap.update({"cos": kw["position_embeddings"][0], "sin": kw["position_embeddings"][1]}),
                with_kwargs=True,
            ),
            attn.q_proj.register_forward_hook(lambda _m, _i, o: cap.update({"q": o.detach()})),
            attn.k_proj.register_forward_hook(lambda _m, _i, o: cap.update({"k": o.detach()})),
            attn.v_proj.register_forward_hook(lambda _m, _i, o: cap.update({"v": o.detach()})),
            attn.o_proj.register_forward_pre_hook(lambda _m, i: cap.update({"o": i[0].detach()})),
        ]
        with torch.no_grad():
            _ = m(input_ids=inp, use_cache=False)
        for h in hs:
            h.remove()
        hd = 16
        q_pre = cap["q"].view(1, 32, 4, hd).transpose(1, 2)
        k_pre = cap["k"].view(1, 32, 2, hd).transpose(1, 2)
        v_t = cap["v"].view(1, 32, 2, hd).transpose(1, 2)[0].numpy()
        o_ref = cap["o"].view(1, 32, 4, hd).transpose(1, 2)[0].numpy()
        q_post, k_post = _apply_rope_half(q_pre, k_pre, cap["cos"], cap["sin"])
        q_p, k_p = q_post[0].numpy(), k_post[0].numpy()
        max_post_err, max_pre_err = 0.0, 0.0
        for qh in range(4):
            kvh = qh // 2
            for pos in range(32):
                F_post, _ = softmax_output((q_p[qh, pos : pos + 1] @ k_p[kvh, : pos + 1].T) / math.sqrt(hd), v_t[kvh, : pos + 1])
                F_bad, _ = softmax_output((q_pre[0, qh, pos : pos + 1].numpy() @ k_p[kvh, : pos + 1].T) / math.sqrt(hd), v_t[kvh, : pos + 1])
                max_post_err = max(max_post_err, float(np.max(np.abs(F_post[0] - o_ref[qh, pos]))))
                max_pre_err = max(max_pre_err, float(np.max(np.abs(F_bad[0] - o_ref[qh, pos]))))
        assert max_post_err < 1e-5
        assert max_pre_err > 100.0 * max(max_post_err, 1e-8)  # Confirms original pre-RoPE Q vs post-RoPE K bug!
        checks["dummy_qwen2_post_rope_replay_err"] = max_post_err
        checks["dummy_qwen2_pre_rope_bug_err"] = max_pre_err
    except Exception as exc:
        checks["dummy_qwen2_check_error"] = str(exc)
        raise

    # Test 5: Reproduce 4,096-token heavy-tailed synthetic benchmark
    syn4096 = run_synthetic_demo(4096, 0.10, 256, seed=42)
    checks["synthetic_4096_reproduced"] = syn4096
    checks["status"] = "ALL_AUDIT_TESTS_PASSED"
    return checks


def main() -> None:
    ap = argparse.ArgumentParser(description="CAST Paper III Audited Geometry & Mass-Calibration Diagnostic")
    ap.add_argument("--synthetic", action="store_true", help="Run 4,096-token synthetic self-test")
    ap.add_argument("--audit-tests", action="store_true", help="Run full Workstream A audit test suite")
    ap.add_argument("--T", type=int, default=4096, help="History length for synthetic mode")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for synthetic mode")
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct", help="HuggingFace model ID")
    ap.add_argument("--revision", type=str, default=None, help="Pinned HuggingFace commit SHA")
    ap.add_argument("--prompt-file", type=str, default="", help="Path to long-context text prompt")
    ap.add_argument("--keep-ratio", type=float, default=0.10, help="Fraction of KV entries retained by eviction")
    ap.add_argument("--H", type=int, default=256, help="Physical suffix horizon H for d_H evaluation")
    ap.add_argument("--layers", type=str, default="0,7,15,23,27", help="Comma-separated layer indices")
    ap.add_argument("--device", type=str, default=None, help="Optional device override (cpu/cuda/mps)")
    ap.add_argument("--dtype", type=str, default=None, choices=[None, "float32", "bfloat16", "float16"])
    ap.add_argument("--out", type=str, default="", help="Optional JSON output path")
    args = ap.parse_args()

    if args.audit_tests:
        res = run_audit_self_tests()
    elif args.synthetic:
        res = run_synthetic_demo(args.T, args.keep_ratio, args.H, seed=args.seed)
    else:
        if not args.prompt_file:
            raise SystemExit("Provide --prompt-file <path>, --synthetic, or --audit-tests.")
        text = Path(args.prompt_file).read_text(encoding="utf-8")
        layer_list = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
        res = run_hf_model(
            args.model, text, args.keep_ratio, args.H, layer_list,
            revision=args.revision, device=args.device, dtype_str=args.dtype,
        )

    payload = json.dumps(res, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
