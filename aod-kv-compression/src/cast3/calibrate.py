"""Workstream C: CAST-Calibrate — Scalar Mass Calibration for Compressed Attention States.

Implements four scalar calibration algorithms for an existing compressed attention state
S_hat = (N_hat, D_hat) given pre-eviction reference statistics (F_true, logD_true) on a
calibration query set Q_cal:
  1. `uniform_ratio`:        c = T / k  (uniform token-count restoration)
  2. `minimax_log_partition`: log c* = 0.5 * (max_q Delta(q) + min_q Delta(q))
  3. `minimax_thompson`:     Exact positive-lift Thompson/Hilbert minimax calibration
                             over the FULL continuous dual value ball ||u||_2 <= 1 in
                             closed form (zero dual-ball sampling error!).
  4. `minimax_dH_direct`:    Exact direct finite-horizon append-observational minimax
                             calibration c_H* = argmin_{c > 0} d_H(S, c * S_hat),
                             solved to global optimality via quasiconvexity + exact
                             Citardauq closed-form sublevel intervals + epigraph bisection
                             (handles flat optimal plateaus without golden-section failure!).

Important operational requirements enforced by this module:
  - Calibration MUST occur BEFORE irreversible eviction unless sufficient reference
    statistics (F_true(q), logD_true(q)) on Q_cal are explicitly retained.
  - When a compressed block is merged with uncompressed future suffix tokens, its scalar
    log-mass correction `log c` is restored globally via `log_weights += log_c` inside
    the joint softmax merge—NEVER renormalizing compressed blocks independently.
  - Empirical optimization on sampled Q_cal is explicitly distinguished from exact
    certification over a specified compact domain (Q, A_H).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Optional, Sequence
import numpy as np


@dataclass
class CalibrationResult:
    """Structured output of a CAST-Calibrate solver."""

    method: str
    log_c: float
    c: float
    objective_value: float
    cert_scope: Literal["sampled_empirical_Q_cal", "exact_specified_domain"]
    plateau_log_c_min: Optional[float] = None
    plateau_log_c_max: Optional[float] = None
    is_flat_plateau: bool = False
    iterations: int = 0
    notes: str = ""


# =============================================================================
# 1. Exact Closed-Form Positive-Lift Thompson / Hilbert Metrics
# =============================================================================

def exact_thompson_lift_extrema(
    F_true: np.ndarray,
    logD_true: np.ndarray,
    F_hat: np.ndarray,
    logD_hat: np.ndarray,
    M: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pointwise sup_{||u||_2<=1} and inf_{||u||_2<=1} of log(P_S(q,u) / P_{S_hat}(q,u)).

    For fixed q, P_S(q, u) / P_{S_hat}(q, u) = (D / D_hat) * (1 + <u, a>) / (1 + <u, b>)
    where a = F / (2 M) and b = F_hat / (2 M) obey ||a||_2, ||b||_2 <= 1/2 under admissibility.
    Maximizing (1 + <u, a>) / (1 + <u, b>) over ||u||_2 <= 1 reduces to the exact quadratic:
        (1 - ||b||^2) lambda^2 - 2 (1 - <a, b>) lambda + (1 - ||a||^2) = 0,
    with exact unique root >= 1:
        r_max(a, b) = ((1 - <a, b>) + sqrt((1 - <a, b>)^2 - (1 - ||a||^2)(1 - ||b||^2))) / (1 - ||b||^2),
    and r_min(a, b) = 1 / r_max(b, a).

    Returns (h_max, h_min) each of shape (n_q,), where:
      h_max[i] = max_{||u||_2 <= 1} log(P_S(q_i, u) / P_{S_hat}(q_i, u)),
      h_min[i] = min_{||u||_2 <= 1} log(P_S(q_i, u) / P_{S_hat}(q_i, u)).
    """
    F_t = F_true.astype(np.float64, copy=False)
    F_h = F_hat.astype(np.float64, copy=False)
    lD_t = logD_true.astype(np.float64, copy=False)
    lD_h = logD_hat.astype(np.float64, copy=False)

    # Under admissibility ||F||, ||F_hat|| <= M, ||a||, ||b|| <= 1/2 so 1 - ||b||^2 >= 3/4 > 0 strictly
    max_norm = max(
        float(np.max(np.linalg.norm(F_t, axis=1))) if F_t.size else 0.0,
        float(np.max(np.linalg.norm(F_h, axis=1))) if F_h.size else 0.0,
    )
    M_eff = max(float(M), max_norm, 1e-12)

    a = F_t / (2.0 * M_eff)
    b = F_h / (2.0 * M_eff)
    aa = np.sum(a * a, axis=1)
    bb = np.sum(b * b, axis=1)
    ab = np.sum(a * b, axis=1)

    one_m_ab = 1.0 - ab
    one_m_aa = np.maximum(1.0 - aa, 1e-15)
    one_m_bb = np.maximum(1.0 - bb, 1e-15)
    disc = np.maximum(0.0, one_m_ab * one_m_ab - one_m_aa * one_m_bb)
    sqrt_disc = np.sqrt(disc)

    r_max_ab = (one_m_ab + sqrt_disc) / one_m_bb
    r_max_ba = (one_m_ab + sqrt_disc) / one_m_aa

    delta_logD = lD_t - lD_h
    h_max = delta_logD + np.log(np.maximum(r_max_ab, 1.0))
    h_min = delta_logD - np.log(np.maximum(r_max_ba, 1.0))
    return h_max, h_min


def exact_thompson_distance(
    F_true: np.ndarray,
    logD_true: np.ndarray,
    F_hat: np.ndarray,
    logD_hat: np.ndarray,
    M: float,
) -> np.ndarray:
    """Exact pointwise Thompson positive-lift metric tau(S, S_hat; q) = max(|h_max|, |h_min|)."""
    h_max, h_min = exact_thompson_lift_extrema(F_true, logD_true, F_hat, logD_hat, M)
    return np.maximum(np.abs(h_max), np.abs(h_min))


# =============================================================================
# 2. Exact Paper II Lemma 1 Evaluator & Quasiconvex Sublevel-Set Primitives
# =============================================================================

def eval_dH_pointwise_on_grid(
    F_true: np.ndarray,
    logD_true: np.ndarray,
    F_hat: np.ndarray,
    logD_hat: np.ndarray,
    log_s_grid: np.ndarray,
    M: float,
    log_c: float = 0.0,
) -> np.ndarray:
    """Evaluate max_{s in grid(q)} (||a_s F - b_s(c) F_hat||_2 + M |a_s - b_s(c)|) per query.

    Here log_s_grid has shape (n_q, n_s); entries of -inf represent the empty suffix s = 0.
    """
    F_t = F_true.astype(np.float64, copy=False)
    F_h = F_hat.astype(np.float64, copy=False)
    lD_t = logD_true.astype(np.float64, copy=False)
    lD_h = logD_hat.astype(np.float64, copy=False) + float(log_c)
    ls = log_s_grid.astype(np.float64, copy=False)

    finite = np.isfinite(ls)
    dt = np.where(finite, np.clip(ls - lD_t[:, None], -60.0, 60.0), -np.inf)
    dh = np.where(finite, np.clip(ls - lD_h[:, None], -60.0, 60.0), -np.inf)
    a = np.where(finite, 1.0 / (1.0 + np.exp(dt)), 1.0)
    b = np.where(finite, 1.0 / (1.0 + np.exp(dh)), 1.0)

    f2 = np.sum(F_t * F_t, axis=1, keepdims=True)
    fh2 = np.sum(F_h * F_h, axis=1, keepdims=True)
    ffh = np.sum(F_t * F_h, axis=1, keepdims=True)
    sq = np.maximum(0.0, a * a * f2 + b * b * fh2 - 2.0 * a * b * ffh)
    vals = np.sqrt(sq) + float(M) * np.abs(a - b)
    return np.max(vals, axis=1)


def build_suffix_mass_grid(
    logD_true: np.ndarray,
    logD_hat: np.ndarray,
    log_smax: np.ndarray,
    *,
    mode: Literal["continuous", "physical_connected"] = "continuous",
    log_wmin: Optional[np.ndarray] = None,
    log_wmax: Optional[np.ndarray] = None,
    H: Optional[int] = None,
    n_grid: int = 96,
) -> np.ndarray:
    """Build a numerically dense log-s grid per query covering [0, s_max(q)] or A_H(q).

    Always includes s = 0 (-inf), s_max, and dense coverage across the range of possible
    geometric means sqrt(c * D * D_hat) over c in [min_q D/D_hat, max_q D/D_hat].
    """
    n_q = logD_true.shape[0]
    delta = logD_true - logD_hat
    u_lo = float(np.min(delta))
    u_hi = float(np.max(delta))
    # Geometric mean log(sqrt(e^u D D_hat)) spans 0.5*(logD_true + logD_hat + u)
    s_star_lo = 0.5 * (logD_true + logD_hat + u_lo)
    s_star_hi = 0.5 * (logD_true + logD_hat + u_hi)
    # Build per-query span covering [min(s_star_lo - 6, log_smax - 16), log_smax]
    lo_bound = np.minimum(s_star_lo - 6.0, log_smax - 16.0)
    hi_bound = log_smax
    t_lin = np.linspace(0.0, 1.0, n_grid)[None, :]  # (1, n_grid)
    grid_span = lo_bound[:, None] + (hi_bound - lo_bound)[:, None] * t_lin

    # Also concentrate points directly inside [s_star_lo - 2, min(s_star_hi + 2, log_smax)]
    focus_lo = np.minimum(s_star_lo - 2.0, log_smax)
    focus_hi = np.minimum(s_star_hi + 2.0, log_smax)
    t_foc = np.linspace(0.0, 1.0, max(24, n_grid // 2))[None, :]
    grid_focus = focus_lo[:, None] + (focus_hi - focus_lo)[:, None] * t_foc

    parts = [np.full((n_q, 1), -np.inf), grid_span, grid_focus, log_smax[:, None]]

    if mode == "physical_connected" and log_wmin is not None and log_wmax is not None and H is not None:
        if H <= 0:
            return np.full((n_q, 1), -np.inf)
        hs_small = np.arange(1, min(H, 16) + 1, dtype=np.float64)
        hs_log = np.unique(np.concatenate([hs_small, np.round(np.geomspace(1, H, min(H, 40)))]))
        log_hs = np.log(hs_log)[None, :]
        parts.extend([
            np.minimum(log_smax[:, None], log_wmin[:, None] + log_hs),
            np.minimum(log_smax[:, None], log_wmax[:, None] + log_hs),
        ])
        raw = np.concatenate(parts, axis=1)
        s_over_wmax = np.exp(np.clip(raw - log_wmax[:, None], -60.0, 60.0))
        s_over_wmin = np.exp(np.clip(raw - log_wmin[:, None], -60.0, 60.0))
        h_lo = np.ceil(s_over_wmax - 1e-12)
        h_hi = np.floor(s_over_wmin + 1e-12)
        is_zero = ~np.isfinite(raw)
        is_att = is_zero | ((h_lo >= 1.0) & (h_lo <= float(H)) & (h_lo <= h_hi))
        return np.where(is_att, raw, -np.inf)

    return np.concatenate(parts, axis=1)


def _sublevel_log_c_bounds_for_t(
    a: np.ndarray,          # (n_q, n_s) in (0, 1]
    finite_s: np.ndarray,   # (n_q, n_s) bool (True where s > 0)
    log_s: np.ndarray,      # (n_q, n_s)
    logD_hat: np.ndarray,   # (n_q, 1)
    e2: np.ndarray,         # (n_q, 1) ||F - F_hat||^2
    fh2: np.ndarray,        # (n_q, 1) ||F_hat||^2
    dot_df_fh: np.ndarray,  # (n_q, 1) <F - F_hat, F_hat>
    M: float,
    t: float,
) -> tuple[bool, float, float]:
    """Exact closed-form intersection of sublevel intervals {u = log c : phi_{q,s}(e^u) <= t}.

    Theorem C2 (Workstream C): Under admissibility ||F||_2, ||F_hat||_2 <= M, for each (q, s)
    with s > 0, psi(b) = ||a F - b F_hat||_2 + M |a - b| is convex on [0, 1], minimized at b = a
    with value a*e. For t >= a*e, {b in [0, 1] : psi(b) <= t} = [max(0, a - delta_-), min(1, a + delta_+)],
    where delta_+, delta_- are given in exact Citardauq closed form (zero division by A = M^2 - ||F_hat||^2):
        A = M^2 - ||F_hat||^2 >= 0,
        C = t^2 - a^2 e^2 >= 0,
        B_+ = M t - a <F - F_hat, F_hat> >= 0,
        B_- = M t + a <F - F_hat, F_hat> >= 0,
        delta_pm = C / (B_pm + sqrt(max(0, B_pm^2 - A C)))  (or t / M if B_pm == 0).
    Inverting b(e^u) = e^u D_hat / (e^u D_hat + s) yields u_pm = log s - log D_hat + logit(b_pm).

    Returns (feasible, u_lower, u_upper).
    """
    # Check necessary condition t >= a * e across all (q, s) (including s = 0 where a = 1)
    ae = a * np.sqrt(e2)
    if float(np.max(ae)) > t + 1e-14:
        return False, float("inf"), float("-inf")

    A = np.maximum(0.0, M * M - fh2)                    # (n_q, 1)
    C = np.maximum(0.0, t * t - (a * a) * e2)           # (n_q, n_s)
    B_pos = np.maximum(0.0, M * t - a * dot_df_fh)      # (n_q, n_s)
    B_neg = np.maximum(0.0, M * t + a * dot_df_fh)      # (n_q, n_s)

    disc_pos = np.maximum(0.0, B_pos * B_pos - A * C)
    disc_neg = np.maximum(0.0, B_neg * B_neg - A * C)
    den_pos = B_pos + np.sqrt(disc_pos)
    den_neg = B_neg + np.sqrt(disc_neg)

    delta_pos = np.where(den_pos > 1e-15, C / np.maximum(den_pos, 1e-15), t / max(M, 1e-15))
    delta_neg = np.where(den_neg > 1e-15, C / np.maximum(den_neg, 1e-15), t / max(M, 1e-15))

    b_hi = a + delta_pos
    b_lo = a - delta_neg

    # Map [b_lo, b_hi] back to u = log c = log_s - logD_hat + log(b / (1 - b)) for s > 0
    # When s == 0 (not finite_s), phi_{q,0}(e^u) = e(q) <= t holds for all u in (-inf, +inf)
    eps_b = 1e-15
    u_lo_mat = np.where(
        finite_s & (b_lo > eps_b),
        log_s - logD_hat + np.log(np.clip(b_lo, eps_b, 1.0 - eps_b)) - np.log(np.clip(1.0 - b_lo, eps_b, 1.0)),
        -np.inf,
    )
    # Guard b_lo >= 1 - eps_b (cannot happen since a < 1 for finite s and delta_neg >= 0)
    u_hi_mat = np.where(
        finite_s & (b_hi < 1.0 - eps_b),
        log_s - logD_hat + np.log(np.clip(b_hi, eps_b, 1.0 - eps_b)) - np.log(np.clip(1.0 - b_hi, eps_b, 1.0)),
        np.inf,
    )

    u_lower = float(np.max(u_lo_mat))
    u_upper = float(np.min(u_hi_mat))
    return (u_lower <= u_upper + 1e-12), u_lower, u_upper


# =============================================================================
# 3. Four CAST-Calibrate Algorithms
# =============================================================================

def calibrate_uniform_ratio(
    T: float,
    k_keep: float,
    *,
    cert_scope: Literal["sampled_empirical_Q_cal", "exact_specified_domain"] = "sampled_empirical_Q_cal",
) -> CalibrationResult:
    """Algorithm 1: Uniform token-count restoration c = T / k."""
    ratio = max(float(T), 1e-12) / max(float(k_keep), 1e-12)
    log_c = math.log(ratio)
    return CalibrationResult(
        method="uniform_T_over_k",
        log_c=log_c,
        c=ratio,
        objective_value=float("nan"),
        cert_scope=cert_scope,
        notes="Uniform length-ratio restoration c = T / k (ignores heavy-tailed selectivity).",
    )


def calibrate_minimax_log_partition(
    logD_true: np.ndarray,
    logD_hat: np.ndarray,
    *,
    cert_scope: Literal["sampled_empirical_Q_cal", "exact_specified_domain"] = "sampled_empirical_Q_cal",
) -> CalibrationResult:
    """Algorithm 2: Minimax log-partition calibration argmin_c max_q |log D(q) - log(c D_hat(q))|."""
    delta = logD_true.astype(np.float64) - logD_hat.astype(np.float64)
    d_max = float(np.max(delta))
    d_min = float(np.min(delta))
    log_c = 0.5 * (d_max + d_min)
    opt_val = 0.5 * (d_max - d_min)
    return CalibrationResult(
        method="minimax_log_partition",
        log_c=log_c,
        c=math.exp(np.clip(log_c, -60.0, 60.0)),
        objective_value=opt_val,
        cert_scope=cert_scope,
        plateau_log_c_min=log_c,
        plateau_log_c_max=log_c,
        is_flat_plateau=False,
        iterations=1,
        notes="Closed-form Chebyshev center of delta(q) = log D(q) - log D_hat(q).",
    )


def calibrate_minimax_thompson(
    F_true: np.ndarray,
    logD_true: np.ndarray,
    F_hat: np.ndarray,
    logD_hat: np.ndarray,
    M: float,
    *,
    cert_scope: Literal["sampled_empirical_Q_cal", "exact_specified_domain"] = "sampled_empirical_Q_cal",
) -> CalibrationResult:
    """Algorithm 3: Exact minimax positive-lift Thompson/Hilbert calibration argmin_{c>0} tau(S, c S_hat).

    Uses exact closed-form extrema over the continuous dual value ball ||u||_2 <= 1:
        log c_tau* = 0.5 * (max_q h_max(q) + min_q h_min(q)),
        min_{c>0} tau(S, c S_hat) = 0.5 * (max_q h_max(q) - min_q h_min(q)) = 0.5 * Hilbert(P_S, P_{S_hat}).
    """
    h_max, h_min = exact_thompson_lift_extrema(F_true, logD_true, F_hat, logD_hat, M)
    M_plus = float(np.max(h_max))
    M_minus = float(np.min(h_min))
    log_c = 0.5 * (M_plus + M_minus)
    opt_tau = 0.5 * (M_plus - M_minus)
    return CalibrationResult(
        method="minimax_thompson_lift",
        log_c=log_c,
        c=math.exp(np.clip(log_c, -60.0, 60.0)),
        objective_value=opt_tau,
        cert_scope=cert_scope,
        plateau_log_c_min=log_c,
        plateau_log_c_max=log_c,
        is_flat_plateau=False,
        iterations=1,
        notes="Exact continuous dual-ball minimax Thompson/Hilbert calibration (0.5 * Hilbert metric).",
    )


def calibrate_minimax_dH_direct(
    F_true: np.ndarray,
    logD_true: np.ndarray,
    F_hat: np.ndarray,
    logD_hat: np.ndarray,
    M: float,
    *,
    log_s_grid: Optional[np.ndarray] = None,
    log_smax: Optional[np.ndarray] = None,
    mode: Literal["continuous", "physical_connected"] = "continuous",
    log_wmin: Optional[np.ndarray] = None,
    log_wmax: Optional[np.ndarray] = None,
    H: Optional[int] = None,
    tol: float = 1e-11,
    max_iter: int = 70,
    cert_scope: Literal["sampled_empirical_Q_cal", "exact_specified_domain"] = "sampled_empirical_Q_cal",
) -> CalibrationResult:
    """Algorithm 4: Direct finite-horizon append-observational minimax calibration.

    Solves:
        c_H* = argmin_{c > 0} max_{q in Q} max_{s in A_H(q)} (||a_s F - b_s(c) F_hat||_2 + M |a_s - b_s(c)|)

    Because each pointwise suffix-error sublevel set is a closed interval under the strictly
    monotone transformation b(c) = c D_hat / (c D_hat + s), the supremum d_H(S, c S_hat) is
    quasiconvex on (0, inf) (and in u = log c on R), with a global minimizer guaranteed inside
    [min_q log(D/D_hat), max_q log(D/D_hat)].

    Uses exact closed-form Citardauq sublevel-set intersection + epigraph bisection on t, which
    converges linearly to global optimality even on flat optimal plateaus (where naive golden-
    section search can fail). When a flat optimal plateau [u_min*, u_max*] exists, projects the
    minimax log-partition center log c_lse* into [u_min*, u_max*] as a principled tie-breaker.
    """
    F_t = F_true.astype(np.float64, copy=False)
    F_h = F_hat.astype(np.float64, copy=False)
    lD_t = logD_true.astype(np.float64, copy=False)
    lD_h = logD_hat.astype(np.float64, copy=False)

    if log_s_grid is None:
        if log_smax is None:
            raise ValueError("Provide either `log_s_grid` or `log_smax`.")
        log_s_grid = build_suffix_mass_grid(
            lD_t, lD_h, log_smax.astype(np.float64, copy=False),
            mode=mode, log_wmin=log_wmin, log_wmax=log_wmax, H=H,
        )
    ls = log_s_grid.astype(np.float64, copy=False)

    # Enforce admissibility for exact sublevel quadratic A = M_eff^2 - ||F_hat||^2 >= 0
    max_norm = max(
        float(np.max(np.linalg.norm(F_t, axis=1))) if F_t.size else 0.0,
        float(np.max(np.linalg.norm(F_h, axis=1))) if F_h.size else 0.0,
    )
    M_eff = max(float(M), max_norm * (1.0 + 1e-12), 1e-12)

    # Precompute invariants across all bisection iterations
    diff_F = F_t - F_h
    e2 = np.sum(diff_F * diff_F, axis=1, keepdims=True)         # (n_q, 1)
    fh2 = np.sum(F_h * F_h, axis=1, keepdims=True)              # (n_q, 1)
    dot_df_fh = np.sum(diff_F * F_h, axis=1, keepdims=True)     # (n_q, 1)

    finite_s = np.isfinite(ls)
    dt = np.where(finite_s, np.clip(ls - lD_t[:, None], -60.0, 60.0), -np.inf)
    a = np.where(finite_s, 1.0 / (1.0 + np.exp(dt)), 1.0)
    lD_h_col = lD_h[:, None]

    # Exact bracket on u = log c (Theorem C2(2))
    delta = lD_t - lD_h
    u_bracket_lo = float(np.min(delta))
    u_bracket_hi = float(np.max(delta))
    u_lse_mid = 0.5 * (u_bracket_lo + u_bracket_hi)

    # Tight initial epigraph bracket [t_lo, t_hi]
    t_lo = float(np.max(a * np.sqrt(e2)))
    t_hi = float(np.max(eval_dH_pointwise_on_grid(F_t, lD_t, F_h, lD_h, ls, M_eff, log_c=u_lse_mid)))
    t_hi = max(t_hi, t_lo)

    # Check if t_lo itself is already feasible (common when e_max dominates suffix mass!)
    feas0, u0_lo, u0_hi = _sublevel_log_c_bounds_for_t(
        a, finite_s, ls, lD_h_col, e2, fh2, dot_df_fh, M_eff, t_lo + 1e-13
    )
    if feas0:
        t_opt = t_lo
        u_lo_final = max(u_bracket_lo, u0_lo) if np.isfinite(u0_lo) else u_bracket_lo
        u_hi_final = min(u_bracket_hi, u0_hi) if np.isfinite(u0_hi) else u_bracket_hi
        if u_lo_final > u_hi_final:
            u_lo_final, u_hi_final = u0_lo, u0_hi
        iters = 1
    else:
        u_lo_final, u_hi_final = u_lse_mid, u_lse_mid
        iters = 0
        for it in range(1, max_iter + 1):
            iters = it
            if t_hi - t_lo <= tol * max(1.0, t_hi):
                break
            t_mid = 0.5 * (t_lo + t_hi)
            feas, u_l, u_u = _sublevel_log_c_bounds_for_t(
                a, finite_s, ls, lD_h_col, e2, fh2, dot_df_fh, M_eff, t_mid
            )
            if feas:
                t_hi = t_mid
                u_lo_final, u_hi_final = u_l, u_u
            else:
                t_lo = t_mid
        t_opt = t_hi

    # Handle infinite / wide plateau cleanly by intersecting with the exact bracket [min delta, max delta]
    # and projecting u_lse_mid inside the optimal plateau!
    p_lo = u_lo_final if np.isfinite(u_lo_final) else u_bracket_lo
    p_hi = u_hi_final if np.isfinite(u_hi_final) else u_bracket_hi
    # Clamp plateau inside [u_bracket_lo, u_bracket_hi] if they overlap
    if max(p_lo, u_bracket_lo) <= min(p_hi, u_bracket_hi) + 1e-9:
        c_lo = max(p_lo, u_bracket_lo)
        c_hi = min(p_hi, u_bracket_hi)
        if c_lo > c_hi:
            c_lo = c_hi = 0.5 * (c_lo + c_hi)
    else:
        c_lo, c_hi = p_lo, p_hi

    is_flat = (c_hi - c_lo) > 1e-5
    log_c_star = float(np.clip(u_lse_mid, c_lo, c_hi))
    # Verify actual evaluated objective at log_c_star (on original M)
    eval_opt = float(np.max(eval_dH_pointwise_on_grid(F_t, lD_t, F_h, lD_h, ls, M, log_c=log_c_star)))

    return CalibrationResult(
        method="minimax_dH_direct",
        log_c=log_c_star,
        c=math.exp(np.clip(log_c_star, -60.0, 60.0)),
        objective_value=eval_opt,
        cert_scope=cert_scope,
        plateau_log_c_min=float(p_lo),
        plateau_log_c_max=float(p_hi),
        is_flat_plateau=bool(is_flat),
        iterations=iters,
        notes=(
            f"[OFFLINE ORACLE] Exact quasiconvex epigraph-bisection solver (mode={mode}, flat_plateau={is_flat}, "
            f"plateau=[{p_lo:.4f}, {p_hi:.4f}], M_eff={M_eff:.4f}). Not default runtime algorithm."
        ),
    )


# =============================================================================
# 4. Pass 2 Safe Calibration Algorithms (Algorithms 6, 7, 8)
# =============================================================================

def calibrate_mass_deficit_gated(
    logD_true: np.ndarray,
    logD_hat: np.ndarray,
    *,
    threshold: float = 0.50,
    stat: Literal["mean", "median", "p25"] = "median",
    clip_nonneg: bool = False,
    cert_scope: Literal["sampled_empirical_Q_cal", "exact_specified_domain"] = "sampled_empirical_Q_cal",
) -> CalibrationResult:
    """Algorithm 6: Mass-deficit threshold-gated fast log-partition calibration.

    Applies closed-form minimax log-partition calibration ONLY when the observed
    mass-deficit summary statistic exceeds `threshold` (avoiding overfitting on
    low-mass-deficit heads such as Llama-3.1-8B where Pass 1 showed mean log_c ~ 0.27).
    """
    h = logD_true.astype(np.float64) - logD_hat.astype(np.float64)
    if stat == "mean":
        deficit = float(np.mean(h))
    elif stat == "p25":
        deficit = float(np.quantile(h, 0.25))
    else:
        deficit = float(np.median(h))

    if abs(deficit) <= float(threshold):
        return CalibrationResult(
            method="mass_deficit_gated",
            log_c=0.0,
            c=1.0,
            objective_value=float(np.max(np.abs(h))),
            cert_scope=cert_scope,
            iterations=1,
            notes=f"Gated OFF (|{stat}(h)|={abs(deficit):.4f} <= {threshold:.3f}).",
        )

    base = calibrate_minimax_log_partition(logD_true, logD_hat, cert_scope=cert_scope)
    log_c = max(0.0, base.log_c) if clip_nonneg else base.log_c
    obj = float(np.max(np.abs(h - log_c)))
    return CalibrationResult(
        method="mass_deficit_gated",
        log_c=log_c,
        c=math.exp(np.clip(log_c, -60.0, 60.0)),
        objective_value=obj,
        cert_scope=cert_scope,
        iterations=1,
        notes=f"Gated ON ({stat}(h)={deficit:.4f}, threshold={threshold:.3f}, log_c={log_c:.4f}).",
    )


def calibrate_safe_conservative(
    logD_true: np.ndarray,
    logD_hat: np.ndarray,
    *,
    shrinkage: float = 1.0,
    quantile_alpha: float = 0.0,
    cert_scope: Literal["sampled_empirical_Q_cal", "exact_specified_domain"] = "sampled_empirical_Q_cal",
) -> CalibrationResult:
    """Algorithm 7: Conservative Safe CAST-Calibrate (Theorem C3).

    For h(q) = log(D(q) / D_hat(q)):
      - If h_min = min_q h(q) > 0 (uniform mass deficit on Q_cal), Theorem C3 proves EVERY
        0 <= log c <= h_min is guaranteed NOT to increase pointwise append-observational error
        phi_{q,s}(c) at ANY q in Q_cal and ANY suffix mass s >= 0. Picks log c = shrinkage * h_min.
      - If h_max = max_q h(q) < 0 (uniform mass surplus on Q_cal), Theorem C3 proves EVERY
        h_max <= log c <= 0 cannot increase phi_{q,s}(c). Picks log c = shrinkage * h_max.
      - If h crosses 0 on Q_cal (mixed deficit/surplus), safely outputs log c = 0.0!

    Note: Setting `quantile_alpha > 0` uses empirical quantiles rather than strict min/max
    (only heuristic on finite Q_cal); strict `quantile_alpha == 0.0` satisfies Theorem C3
    pointwise on every query in Q_cal. Always distinguish finite-bank guarantees from
    uniform continuous-domain certification!
    """
    h = logD_true.astype(np.float64) - logD_hat.astype(np.float64)
    if quantile_alpha > 0.0:
        h_lo = float(np.quantile(h, quantile_alpha))
        h_hi = float(np.quantile(h, 1.0 - quantile_alpha))
    else:
        h_lo = float(np.min(h))
        h_hi = float(np.max(h))

    eta = float(np.clip(shrinkage, 0.0, 1.0))
    if h_lo > 0.0:
        log_c = eta * h_lo
        regime = "uniform_deficit"
    elif h_hi < 0.0:
        log_c = eta * h_hi
        regime = "uniform_surplus"
    else:
        log_c = 0.0
        regime = "sign_crossing_noop"

    obj = float(np.max(np.abs(h - log_c)))
    return CalibrationResult(
        method="safe_conservative",
        log_c=log_c,
        c=math.exp(np.clip(log_c, -60.0, 60.0)),
        objective_value=obj,
        cert_scope=cert_scope,
        plateau_log_c_min=min(0.0, h_hi) if h_hi < 0.0 else 0.0,
        plateau_log_c_max=max(0.0, h_lo) if h_lo > 0.0 else 0.0,
        iterations=1,
        notes=(
            f"Theorem C3 safe interval ({regime}: h_min={h_lo:.4f}, h_max={h_hi:.4f}, "
            f"shrinkage={eta:.2f}, log_c={log_c:.4f}; finite-bank Q_cal check, NOT uniform domain cert)."
        ),
    )


def calibrate_validation_gated(
    logD_cal_true: np.ndarray,
    logD_cal_hat: np.ndarray,
    F_val_true: np.ndarray,
    logD_val_true: np.ndarray,
    F_val_hat: np.ndarray,
    logD_val_hat: np.ndarray,
    M: float,
    *,
    F_suf_val: Optional[np.ndarray] = None,
    logD_suf_val: Optional[np.ndarray] = None,
    log_smax_val: Optional[np.ndarray] = None,
    min_rel_improve: float = 0.01,
    candidate_log_cs: Optional[Sequence[float]] = None,
    cert_scope: Literal["sampled_empirical_Q_cal", "exact_specified_domain"] = "sampled_empirical_Q_cal",
) -> CalibrationResult:
    """Algorithm 8: Held-out validation-gated calibration.

    Fits candidate scalar corrections ONLY on `Q_cal` (safe_conservative, minimax_log_partition,
    half-shrunk log_partition, and optional extra candidates), evaluates each candidate on a
    strictly DISJOINT validation window `Q_val` (using realized merged suffix error if a
    validation suffix is provided, else exact validation d_H), and accepts the best candidate
    ONLY if it beats log_c = 0 by at least `min_rel_improve` relative reduction.
    """
    c_safe = calibrate_safe_conservative(logD_cal_true, logD_cal_hat, cert_scope=cert_scope).log_c
    c_lse = calibrate_minimax_log_partition(logD_cal_true, logD_cal_hat, cert_scope=cert_scope).log_c
    cands = [0.0, c_safe, 0.5 * c_lse, c_lse]
    if candidate_log_cs is not None:
        cands.extend(float(x) for x in candidate_log_cs)

    # Deduplicate candidates while keeping 0.0 first
    uniq_cands: list[float] = []
    for lc in cands:
        if not any(abs(lc - u) < 1e-6 for u in uniq_cands):
            uniq_cands.append(lc)

    F_vt = F_val_true.astype(np.float64, copy=False)
    F_vh = F_val_hat.astype(np.float64, copy=False)
    lD_vt = logD_val_true.astype(np.float64, copy=False)
    lD_vh = logD_val_hat.astype(np.float64, copy=False)

    def _eval_val_loss(lc: float) -> float:
        if F_suf_val is not None and logD_suf_val is not None:
            # Realized merged-suffix L2 error on held-out Q_val
            lDs = logD_suf_val.astype(np.float64, copy=False)
            Fs = F_suf_val.astype(np.float64, copy=False)
            a_t = 1.0 / (1.0 + np.exp(np.clip(lDs - lD_vt, -60.0, 60.0)))
            a_h = 1.0 / (1.0 + np.exp(np.clip(lDs - (lD_vh + lc), -60.0, 60.0)))
            F_m_t = a_t[:, None] * F_vt + (1.0 - a_t)[:, None] * Fs
            F_m_h = a_h[:, None] * F_vh + (1.0 - a_h)[:, None] * Fs
            return float(np.mean(np.linalg.norm(F_m_t - F_m_h, axis=1)))
        # Otherwise use exact validation finite-horizon d_H mean
        ls_max = log_smax_val if log_smax_val is not None else (np.maximum(lD_vt, lD_vh) + 2.0)
        grid = build_suffix_mass_grid(lD_vt, lD_vh, ls_max.astype(np.float64), mode="continuous", n_grid=32)
        return float(np.mean(eval_dH_pointwise_on_grid(F_vt, lD_vt, F_vh, lD_vh, grid, M, log_c=lc)))

    base_loss = _eval_val_loss(0.0)
    best_lc = 0.0
    best_loss = base_loss
    for lc in uniq_cands[1:]:
        loss = _eval_val_loss(lc)
        if loss < best_loss:
            best_loss = loss
            best_lc = lc

    accepted = best_lc != 0.0 and (base_loss - best_loss) >= float(min_rel_improve) * max(base_loss, 1e-12)
    final_lc = best_lc if accepted else 0.0
    final_loss = best_loss if accepted else base_loss
    return CalibrationResult(
        method="validation_gated",
        log_c=final_lc,
        c=math.exp(np.clip(final_lc, -60.0, 60.0)),
        objective_value=final_loss,
        cert_scope=cert_scope,
        iterations=len(uniq_cands),
        notes=(
            f"Disjoint Q_val gate ({'ACCEPTED' if accepted else 'REJECTED'}: "
            f"base={base_loss:.5f}, best={best_loss:.5f}, log_c={final_lc:.4f})."
        ),
    )


def fit_all_four_calibrators(
    F_cal_true: np.ndarray,
    logD_cal_true: np.ndarray,
    F_cal_hat: np.ndarray,
    logD_cal_hat: np.ndarray,
    M: float,
    T_orig: float,
    k_kept: float,
    log_smax_cal: np.ndarray,
    *,
    log_wmin_cal: Optional[np.ndarray] = None,
    log_wmax_cal: Optional[np.ndarray] = None,
    H: Optional[int] = None,
    dH_mode: Literal["continuous", "physical_connected"] = "continuous",
    cert_scope: Literal["sampled_empirical_Q_cal", "exact_specified_domain"] = "sampled_empirical_Q_cal",
) -> dict[str, CalibrationResult]:
    """Fit all four Workstream C calibration algorithms plus uncalibrated baseline (log c = 0)."""
    return {
        "uncalibrated": CalibrationResult(
            method="uncalibrated", log_c=0.0, c=1.0,
            objective_value=float(np.max(np.abs(logD_cal_true - logD_cal_hat))),
            cert_scope=cert_scope, notes="No scalar mass calibration (log c = 0).",
        ),
        "uniform_T_over_k": calibrate_uniform_ratio(T_orig, k_kept, cert_scope=cert_scope),
        "minimax_log_partition": calibrate_minimax_log_partition(
            logD_cal_true, logD_cal_hat, cert_scope=cert_scope
        ),
        "minimax_thompson_lift": calibrate_minimax_thompson(
            F_cal_true, logD_cal_true, F_cal_hat, logD_cal_hat, M, cert_scope=cert_scope
        ),
        "minimax_dH_direct": calibrate_minimax_dH_direct(
            F_cal_true, logD_cal_true, F_cal_hat, logD_cal_hat, M,
            log_smax=log_smax_cal, mode=dH_mode,
            log_wmin=log_wmin_cal, log_wmax=log_wmax_cal, H=H,
            cert_scope=cert_scope,
        ),
    }


def fit_all_eight_calibrators(
    F_cal_true: np.ndarray,
    logD_cal_true: np.ndarray,
    F_cal_hat: np.ndarray,
    logD_cal_hat: np.ndarray,
    M: float,
    T_orig: float,
    k_kept: float,
    log_smax_cal: np.ndarray,
    *,
    F_val_true: Optional[np.ndarray] = None,
    logD_val_true: Optional[np.ndarray] = None,
    F_val_hat: Optional[np.ndarray] = None,
    logD_val_hat: Optional[np.ndarray] = None,
    F_suf_val: Optional[np.ndarray] = None,
    logD_suf_val: Optional[np.ndarray] = None,
    log_smax_val: Optional[np.ndarray] = None,
    log_wmin_cal: Optional[np.ndarray] = None,
    log_wmax_cal: Optional[np.ndarray] = None,
    H: Optional[int] = None,
    deficit_threshold: float = 0.50,
    dH_mode: Literal["continuous", "physical_connected"] = "continuous",
    cert_scope: Literal["sampled_empirical_Q_cal", "exact_specified_domain"] = "sampled_empirical_Q_cal",
) -> dict[str, CalibrationResult]:
    """Fit all 8 Pass 2 calibration algorithms (1..5 Pass 1 + 6..8 Safe/Gated Pass 2)."""
    res = fit_all_four_calibrators(
        F_cal_true, logD_cal_true, F_cal_hat, logD_cal_hat, M, T_orig, k_kept, log_smax_cal,
        log_wmin_cal=log_wmin_cal, log_wmax_cal=log_wmax_cal, H=H, dH_mode=dH_mode, cert_scope=cert_scope,
    )
    res["mass_deficit_gated"] = calibrate_mass_deficit_gated(
        logD_cal_true, logD_cal_hat, threshold=deficit_threshold, cert_scope=cert_scope,
    )
    res["safe_conservative"] = calibrate_safe_conservative(
        logD_cal_true, logD_cal_hat, shrinkage=1.0, cert_scope=cert_scope,
    )
    if F_val_true is not None and logD_val_true is not None and F_val_hat is not None and logD_val_hat is not None:
        res["validation_gated"] = calibrate_validation_gated(
            logD_cal_true, logD_cal_hat, F_val_true, logD_val_true, F_val_hat, logD_val_hat, M,
            F_suf_val=F_suf_val, logD_suf_val=logD_suf_val, log_smax_val=log_smax_val,
            candidate_log_cs=[res["minimax_thompson_lift"].log_c],
            cert_scope=cert_scope,
        )
    else:
        # Internal disjoint 60/40 split of Q_cal if external Q_val not supplied
        n_c = logD_cal_true.shape[0]
        split = max(1, int(0.6 * n_c))
        if split < n_c:
            res["validation_gated"] = calibrate_validation_gated(
                logD_cal_true[:split], logD_cal_hat[:split],
                F_cal_true[split:], logD_cal_true[split:],
                F_cal_hat[split:], logD_cal_hat[split:], M,
                log_smax_val=log_smax_cal[split:],
                cert_scope=cert_scope,
            )
        else:
            res["validation_gated"] = res["safe_conservative"]
    return res
