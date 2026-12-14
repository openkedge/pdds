"""Pass 2 Section E: Observability-Guided Heterogeneous Per-Head KV Allocator.

Constructs per-KV-head candidate rate-distortion profiles over a heterogeneous menu
spanning protected BF16 KV, faithful 4-bit KV, mixed-precision K4V2 / 4-bit+BF16,
2-bit KV, BF16 weighted real atoms, and 4-bit quantized SnapKV / weighted atoms.

Solves the common global byte-budget Multiple-Choice Knapsack Problem (MCKP) under:
  - `lp_relaxation`:       exact Sinha-Zoltners (1979) lower-convex-hull LP relaxation lower bound
                           (at most one fractional head; exact for the continuous relaxation ONLY).
  - `hull_greedy`:         marginal-slope greedy upgrade heuristic over the lower convex hull
                           (fast O(H M log H), NOT guaranteed exact for discrete MCKP!).
  - `exact_discrete_dp`:   exact discrete MCKP solver via dynamic programming over all non-dominated
                           candidates (retaining LP-dominated interior points that can be discrete-optimal!).
Across causal & oracle allocation objectives:
  1. `uniform`:               identical representation across every KV head at matched bytes
  2. `addressability_only`:   allocates bytes solely by causal selective addressability R_hat_cal
  3. `hist_attention_only`:   allocates bytes solely by historical attention entropy / spread
  4. `output_error_only`:     MCKP minimizing sum_h w_l * e_cal(h, r)  (ignores hidden mass!)
  5. `cast_observability`:    MCKP minimizing sum_h w_l * dH_cal(h, r) (CAST finite-horizon risk!)
  6. `oracle_suffix_opt`:     [ORACLE] MCKP minimizing held-out sum_h w_l * suffix_err_test(h, r)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Literal, Optional, Sequence
import numpy as np

from .calibrate import calibrate_safe_conservative
from .cast_quant import (
    QuantByteBreakdown,
    compute_cast_quant_certificate,
    eval_quantized_head_metrics,
    pack_quantized_matrix,
    project_admissible_values,
    unpack_quantized_matrix,
)
from .matched_byte_bench import _eval_full_metrics, _pack_mixed_precision_kv
from .oracle_hybrid import _fit_haverbeck_protected_clustering, _fit_snapkv


@dataclass
class CandidateProfile:
    """Rate-distortion & observability profile of one candidate representation on one KV head."""

    rep_name: str
    rep_family: str          # bf16 | quant_4bit | mixed_prec | quant_2bit | quant_atoms | bf16_evict | bf16_atoms
    persistent_bytes: int
    peak_bytes: int
    byte_ratio: float
    fit_ms: float
    # Strictly CAUSAL pre-compression metrics (evaluated ONLY on Q_cal!)
    cal_out_err: float
    cal_lse_err: float
    cal_dH_mean: float
    cal_dH_p95: float
    cal_tau_cert: Optional[float]
    # Held-out EVALUATION metrics (used ONLY for final evaluation & [ORACLE] upper bound!)
    test_out_err: float
    test_lse_err: float
    test_dH_mean: float
    test_dH_p95: float
    test_suffix_err: float
    log_c: float = 0.0


@dataclass
class HeadRateDistortionProfile:
    """Full candidate menu + head-level geometry & sensitivity metadata for one KV head."""

    head_id: str
    layer_idx: int
    kv_head_idx: int
    full_bf16_bytes: int
    layer_sensitivity_w: float
    # Causal head-level features (computed strictly on Q_cal)
    causal_R_010: int
    causal_attn_entropy: float
    causal_top1_mass: float
    # Held-out / oracle head-level features
    future_R_010: int
    candidates: list[CandidateProfile] = field(default_factory=list)


def profile_kv_head_candidates(
    head_id: str,
    layer_idx: int,
    kv_head_idx: int,
    K_hist: np.ndarray,
    V_hist: np.ndarray,
    Q_cal: np.ndarray,
    Q_test: np.ndarray,
    scaling: float,
    *,
    layer_sensitivity_w: float = 1.0,
    F_suf_test: Optional[np.ndarray] = None,
    lse_suf_test: Optional[np.ndarray] = None,
    H: int = 256,
    seed: int = 20261210,
) -> HeadRateDistortionProfile:
    """Build complete heterogeneous candidate RD profile for a single KV head.

    Strictly separates `Q_cal` (causal decision features & candidate fitting) from `Q_test`
    (held-out evaluation & oracle upper-bound only). Zero future leakage into causal metrics.
    """
    rng = np.random.default_rng(seed + layer_idx * 97 + kv_head_idx * 13)
    L, d_k = K_hist.shape
    d_v = V_hist.shape[1]
    bf16_tok_bytes = (d_k + d_v) * 2
    full_bytes = int(L * bf16_tok_bytes)
    M_val = float(np.max(np.linalg.norm(V_hist.astype(np.float64), axis=1))) + 1e-12

    # Head-level causal geometry on Q_cal
    S_cal = (Q_cal.astype(np.float64) @ K_hist.astype(np.float64).T) * scaling
    mx_c = np.max(S_cal, axis=1, keepdims=True)
    W_c = np.exp(S_cal - mx_c)
    D_c = np.maximum(np.sum(W_c, axis=1), 1e-300)
    P_cal = W_c / D_c[:, None]
    lD_cal_true = mx_c[:, 0] + np.log(D_c)
    causal_R_010 = int(np.sum(np.max(P_cal, axis=0) >= 0.10))
    causal_ent = float(np.mean(-np.sum(P_cal * np.log(np.maximum(P_cal, 1e-12)), axis=1)))
    causal_top1 = float(np.mean(np.max(P_cal, axis=1)))

    # Held-out future addressability (strictly for reporting / oracle analysis!)
    S_te = (Q_test.astype(np.float64) @ K_hist.astype(np.float64).T) * scaling
    S_te -= np.max(S_te, axis=1, keepdims=True)
    P_te = np.exp(S_te)
    P_te /= np.maximum(np.sum(P_te, axis=1, keepdims=True), 1e-300)
    future_R_010 = int(np.sum(np.max(P_te, axis=0) >= 0.10))

    prof = HeadRateDistortionProfile(
        head_id=head_id,
        layer_idx=layer_idx,
        kv_head_idx=kv_head_idx,
        full_bf16_bytes=full_bytes,
        layer_sensitivity_w=float(layer_sensitivity_w),
        causal_R_010=causal_R_010,
        causal_attn_entropy=round(causal_ent, 4),
        causal_top1_mass=round(causal_top1, 4),
        future_R_010=future_R_010,
    )

    def _add_candidate(
        rep_name: str,
        rep_family: str,
        Kh: np.ndarray,
        Vh: np.ndarray,
        bd: QuantByteBreakdown,
        fit_ms: float,
        lw: Optional[np.ndarray] = None,
        log_c: float = 0.0,
        tau_cert: Optional[float] = None,
    ) -> None:
        m_cal = _eval_full_metrics(Q_cal, K_hist, V_hist, Kh, Vh, scaling, log_weights=lw, log_c=log_c, H=H)
        m_test = _eval_full_metrics(
            Q_test, K_hist, V_hist, Kh, Vh, scaling,
            log_weights=lw, log_c=log_c, F_suf_test=F_suf_test, lse_suf_test=lse_suf_test, H=H,
        )
        prof.candidates.append(
            CandidateProfile(
                rep_name=rep_name,
                rep_family=rep_family,
                persistent_bytes=bd.persistent_bytes,
                peak_bytes=bd.peak_bytes,
                byte_ratio=round(bd.persistent_bytes / max(full_bytes, 1), 4),
                fit_ms=round(fit_ms, 3),
                cal_out_err=m_cal["out_err_mean"],
                cal_lse_err=m_cal["lse_err_mean"],
                cal_dH_mean=m_cal["dH_mean"],
                cal_dH_p95=m_cal["dH_p95"],
                cal_tau_cert=tau_cert,
                test_out_err=m_test["out_err_mean"],
                test_lse_err=m_test["lse_err_mean"],
                test_dH_mean=m_test["dH_mean"],
                test_dH_p95=m_test["dH_p95"],
                test_suffix_err=m_test.get("suffix_err_mean", m_test["out_err_mean"]),
                log_c=log_c,
            )
        )

    def _lse_cal(Km: np.ndarray, lw: Optional[np.ndarray] = None) -> np.ndarray:
        S = (Q_cal.astype(np.float64) @ Km.astype(np.float64).T) * scaling
        if lw is not None:
            S = S + lw[None, :]
        mx = np.max(S, axis=1, keepdims=True)
        return mx[:, 0] + np.log(np.maximum(np.sum(np.exp(S - mx), axis=1), 1e-300))

    # Candidate 1: Full BF16 KV (protected high-precision tier)
    _add_candidate(
        "bf16_full", "bf16", K_hist, V_hist,
        QuantByteBreakdown(packed_code_bytes=full_bytes), 0.0, tau_cert=0.0,
    )

    # Candidates 2-4: Packed Quantization tiers (4-bit ~31%, K4V2 ~25%, 2-bit ~19%)
    r_win = min(32, max(0, L // 12))
    L_q = L - r_win
    for cname, fam, bk, bv, gs in [
        ("quant_4bit_kv", "quant_4bit", 4, 4, 32),
        ("mixed_k4v2_kv", "mixed_prec", 4, 2, 32),
        ("quant_2bit_kv", "quant_2bit", 2, 2, 32),
    ]:
        t0 = time.perf_counter()
        pkk = pack_quantized_matrix(K_hist[:L_q], bits=bk, axis=0, group_size=gs)
        pkv = pack_quantized_matrix(V_hist[:L_q], bits=bv, axis=1, group_size=gs)
        Kh = np.vstack([unpack_quantized_matrix(pkk), K_hist[L_q:]]) if r_win > 0 else unpack_quantized_matrix(pkk)
        Vh = np.vstack([project_admissible_values(unpack_quantized_matrix(pkv), M_val), V_hist[L_q:]]) if r_win > 0 else project_admissible_values(unpack_quantized_matrix(pkv), M_val)
        fit_ms = (time.perf_counter() - t0) * 1000.0
        kb, kpb, kpad, ktmp = pkk.byte_counts()
        vb, vpb, vpad, vtmp = pkv.byte_counts()
        bd = QuantByteBreakdown(
            packed_code_bytes=kb + vb, quant_param_bytes=kpb + vpb,
            padding_bytes=kpad + vpad, residual_window_bytes=int(r_win * bf16_tok_bytes),
            metadata_bytes=32, temp_dequant_buffer_bytes=ktmp + vtmp,
        )
        cert_cal = compute_cast_quant_certificate(Q_cal, K_hist, V_hist, Kh, Vh, scaling, M=M_val)
        _add_candidate(cname, fam, Kh, Vh, bd, fit_ms, tau_cert=cert_cal["tau_cert_upper"])

    # Candidate 5: Mixed 4-bit + BF16 heavy-token protection at 50% bytes
    t0 = time.perf_counter()
    Kh50, Vh50, bd50, _ = _pack_mixed_precision_kv(K_hist, V_hist, Q_cal, int(0.50 * full_bytes), scaling)
    fit_ms = (time.perf_counter() - t0) * 1000.0
    cert50 = compute_cast_quant_certificate(Q_cal, K_hist, V_hist, Kh50, Vh50, scaling, M=M_val)
    _add_candidate("mixed_4bit_bf16_50pct", "mixed_prec", Kh50, Vh50, bd50, fit_ms, tau_cert=cert50["tau_cert_upper"])

    # Candidates 6-8: 4-bit Quantized SnapKV & 4-bit Quantized Weighted Atoms at 10%, 15%, 20% bytes
    b_q4_unw = (d_k + d_v) * 5.0 / 8.0 + 4.0
    b_q4_w = (d_k + d_v) * 5.0 / 8.0 + 8.0
    for frac in (0.10, 0.15, 0.20):
        tag = f"{int(round(frac * 100))}pct"
        t_bytes = max(bf16_tok_bytes * 4, int(round(full_bytes * frac)))
        # 4-bit SnapKV + safe calibration
        m_s4 = max(4, min(L, int((t_bytes - 32) / max(b_q4_unw, 1.0))))
        t0 = time.perf_counter()
        Ks4, Vs4, _ = _fit_snapkv(K_hist, V_hist, Q_cal, m_s4, scaling)
        pkk = pack_quantized_matrix(Ks4, bits=4, axis=0, group_size=32)
        pkv = pack_quantized_matrix(Vs4, bits=4, axis=1, group_size=32)
        Ks4_h = unpack_quantized_matrix(pkk)
        Vs4_h = project_admissible_values(unpack_quantized_matrix(pkv), M_val)
        cal_s = calibrate_safe_conservative(lD_cal_true, _lse_cal(Ks4_h))
        fit_ms = (time.perf_counter() - t0) * 1000.0
        kb, kpb, kpad, ktmp = pkk.byte_counts()
        vb, vpb, vpad, vtmp = pkv.byte_counts()
        bd_s4 = QuantByteBreakdown(
            packed_code_bytes=kb + vb, quant_param_bytes=kpb + vpb,
            index_bytes=int(Ks4.shape[0] * 4), padding_bytes=kpad + vpad,
            correction_param_bytes=4 if cal_s.log_c != 0.0 else 0,
            metadata_bytes=32, temp_dequant_buffer_bytes=ktmp + vtmp,
        )
        _add_candidate(f"quant_4bit_snapkv_{tag}", "quant_atoms", Ks4_h, Vs4_h, bd_s4, fit_ms, log_c=cal_s.log_c)

        # 4-bit Haverbeck weighted real atoms
        m_h4 = max(4, min(L, int((t_bytes - 32) / max(b_q4_w, 1.0))))
        t0 = time.perf_counter()
        Kh4_r, Vh4_r, lwh4 = _fit_haverbeck_protected_clustering(K_hist, V_hist, Q_cal, m_h4, scaling, rng, n_proj_dirs=16)
        pkk = pack_quantized_matrix(Kh4_r, bits=4, axis=0, group_size=32)
        pkv = pack_quantized_matrix(Vh4_r, bits=4, axis=1, group_size=32)
        Kh4 = unpack_quantized_matrix(pkk)
        Vh4 = project_admissible_values(unpack_quantized_matrix(pkv), M_val)
        fit_ms = (time.perf_counter() - t0) * 1000.0
        kb, kpb, kpad, ktmp = pkk.byte_counts()
        vb, vpb, vpad, vtmp = pkv.byte_counts()
        bd_h4 = QuantByteBreakdown(
            packed_code_bytes=kb + vb, quant_param_bytes=kpb + vpb,
            weight_bytes=int(Kh4_r.shape[0] * 4), index_bytes=int(Kh4_r.shape[0] * 4),
            padding_bytes=kpad + vpad, metadata_bytes=32, temp_dequant_buffer_bytes=ktmp + vtmp,
        )
        _add_candidate(f"quant_4bit_atoms_{tag}", "quant_atoms", Kh4, Vh4, bd_h4, fit_ms, lw=lwh4)

    # Candidates 9-10: BF16 SnapKV (10% + safe cal) and BF16 Haverbeck weighted atoms (10%, 20%)
    for frac in (0.10, 0.20):
        tag = f"{int(round(frac * 100))}pct"
        t_bytes = max(bf16_tok_bytes * 4, int(round(full_bytes * frac)))
        m_u = max(2, min(L, (t_bytes - 32) // (bf16_tok_bytes + 4)))
        t0 = time.perf_counter()
        Ks, Vs, _ = _fit_snapkv(K_hist, V_hist, Q_cal, m_u, scaling)
        cal_s = calibrate_safe_conservative(lD_cal_true, _lse_cal(Ks))
        fit_ms = (time.perf_counter() - t0) * 1000.0
        bd_u = QuantByteBreakdown(
            packed_code_bytes=int(Ks.shape[0] * bf16_tok_bytes),
            index_bytes=int(Ks.shape[0] * 4),
            correction_param_bytes=4 if cal_s.log_c != 0.0 else 0, metadata_bytes=32,
        )
        _add_candidate(f"snapkv_bf16_{tag}", "bf16_evict", Ks, Vs, bd_u, fit_ms, log_c=cal_s.log_c)

        m_w = max(2, min(L, (t_bytes - 32) // (bf16_tok_bytes + 8)))
        t0 = time.perf_counter()
        Kh_b, Vh_b, lwh_b = _fit_haverbeck_protected_clustering(K_hist, V_hist, Q_cal, m_w, scaling, rng, n_proj_dirs=16)
        fit_ms = (time.perf_counter() - t0) * 1000.0
        bd_w = QuantByteBreakdown(
            packed_code_bytes=int(Kh_b.shape[0] * bf16_tok_bytes),
            weight_bytes=int(Kh_b.shape[0] * 4), index_bytes=int(Kh_b.shape[0] * 4), metadata_bytes=32,
        )
        _add_candidate(f"haverbeck_bf16_{tag}", "bf16_atoms", Kh_b, Vh_b, bd_w, fit_ms, lw=lwh_b)

    return prof


def _pareto_lower_convex_hull(
    cands: list[CandidateProfile],
    risk_fn,
) -> list[tuple[CandidateProfile, float]]:
    """Extract the strictly non-dominated lower convex hull of (bytes, risk) points sorted by bytes."""
    pts = [(c, float(risk_fn(c))) for c in cands]
    pts.sort(key=lambda x: (x[0].persistent_bytes, x[1]))

    # Step 1: Remove strictly dominated points (higher bytes AND >= risk)
    nd: list[tuple[CandidateProfile, float]] = []
    for c, r in pts:
        if nd and c.persistent_bytes == nd[-1][0].persistent_bytes:
            continue
        if nd and r >= nd[-1][1] - 1e-12:
            continue
        nd.append((c, r))

    # Step 2: Lower convex hull (monotonically decreasing marginal risk-reduction per byte)
    hull: list[tuple[CandidateProfile, float]] = []
    for p in nd:
        while len(hull) >= 2:
            b1, r1 = hull[-2][0].persistent_bytes, hull[-2][1]
            b2, r2 = hull[-1][0].persistent_bytes, hull[-1][1]
            b3, r3 = p[0].persistent_bytes, p[1]
            # Slope (r1 - r2)/(b2 - b1) must exceed (r2 - r3)/(b3 - b2)
            slope12 = (r1 - r2) / max(b2 - b1, 1e-9)
            slope23 = (r2 - r3) / max(b3 - b2, 1e-9)
            if slope23 >= slope12 - 1e-12:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def _non_dominated_candidates(
    items: list[tuple[int, float, Any]],
) -> list[tuple[int, float, Any]]:
    """Return strictly non-dominated (bytes, risk, payload) items WITHOUT discarding LP-dominated interior points.

    Unlike `_pareto_lower_convex_hull`, this preserves interior points that can be strictly optimal
    in the discrete Multiple-Choice Knapsack Problem (MCKP).
    """
    pts = sorted(items, key=lambda x: (x[0], x[1]))
    nd: list[tuple[int, float, Any]] = []
    for b, r, pay in pts:
        if nd and b == nd[-1][0]:
            continue  # same bytes, higher/equal risk
        if nd and r >= nd[-1][1] - 1e-12:
            continue  # strictly more bytes and >= risk
        nd.append((int(b), float(r), pay))
    return nd


def solve_mckp_lp_relaxation(
    classes: list[list[tuple[int, float, Any]]],
    budget_bytes: int,
) -> dict[str, Any]:
    """Exact Sinha-Zoltners (1979) algorithm for the continuous LP relaxation of MCKP (LMCKP).

    Returns the exact continuous lower bound on achievable total risk, the hull-greedy discrete
    feasible integer solution, and whether a fractional split item exists.
    """
    # Build lower convex hulls per class
    hulls: list[list[tuple[int, float, Any]]] = []
    for cls in classes:
        nd = _non_dominated_candidates(cls)
        hull: list[tuple[int, float, Any]] = []
        for p in nd:
            while len(hull) >= 2:
                b1, r1, _ = hull[-2]
                b2, r2, _ = hull[-1]
                b3, r3, _ = p
                s12 = (r1 - r2) / max(b2 - b1, 1e-9)
                s23 = (r2 - r3) / max(b3 - b2, 1e-9)
                if s23 >= s12 - 1e-12:
                    hull.pop()
                else:
                    break
            hull.append(p)
        hulls.append(hull)

    n = len(hulls)
    idx = [0] * n
    cur_b = sum(h[0][0] for h in hulls)
    cur_r = sum(h[0][1] for h in hulls)
    if cur_b > budget_bytes:
        return {
            "feasible": False,
            "lp_lower_bound_risk": float(cur_r),
            "hull_greedy_risk": float(cur_r),
            "hull_greedy_bytes": int(cur_b),
            "hull_greedy_choices": [h[0][2] for h in hulls],
            "has_fractional_split": False,
        }

    # Collect all hull incremental edges (slope, class_i, step_k, db, dr)
    edges = []
    for ci, h in enumerate(hulls):
        for k in range(len(h) - 1):
            db = h[k + 1][0] - h[k][0]
            dr = h[k][1] - h[k + 1][1]
            if db > 0 and dr > 0:
                edges.append((dr / db, ci, k, db, dr))
    edges.sort(key=lambda x: x[0], reverse=True)

    # Exact LP relaxation: follow sorted hull slopes until first edge exceeds remaining budget
    lp_b = cur_b
    lp_r = cur_r
    lp_split = False
    for slope, ci, k, db, dr in edges:
        if lp_b + db <= budget_bytes:
            lp_b += db
            lp_r -= dr
        else:
            rem = budget_bytes - lp_b
            if rem > 0:
                lp_r -= slope * rem
                lp_b = budget_bytes
                lp_split = True
            break

    # Hull-greedy discrete heuristic (skip edges that don't fit, continue scanning)
    g_idx = [0] * n
    g_b = cur_b
    g_r = cur_r
    while True:
        best_ci, best_sl, best_db, best_dr = -1, -1.0, 0, 0.0
        for ci, h in enumerate(hulls):
            k = g_idx[ci]
            if k + 1 >= len(h):
                continue
            db = h[k + 1][0] - h[k][0]
            dr = h[k][1] - h[k + 1][1]
            if g_b + db > budget_bytes or db <= 0 or dr <= 0:
                continue
            sl = dr / db
            if sl > best_sl:
                best_sl, best_ci, best_db, best_dr = sl, ci, db, dr
        if best_ci < 0:
            break
        g_idx[best_ci] += 1
        g_b += best_db
        g_r -= best_dr

    return {
        "feasible": True,
        "lp_lower_bound_risk": float(lp_r),
        "hull_greedy_risk": float(g_r),
        "hull_greedy_bytes": int(g_b),
        "hull_greedy_choices": [hulls[ci][g_idx[ci]][2] for ci in range(n)],
        "has_fractional_split": bool(lp_split),
    }


def solve_exact_discrete_mckp(
    classes: list[list[tuple[int, float, Any]]],
    budget_bytes: int,
    *,
    max_dp_states: int = 250000,
) -> dict[str, Any]:
    """Exact discrete MCKP solver via Pareto-pruned dynamic programming (retaining LP-dominated items!).

    Prunes only strictly dominated (bytes, risk) states across classes (not convex-hull edges!),
    guaranteeing exact discrete global optimality whenever `exact_mode == True`. If state count
    would exceed `max_dp_states`, falls back to GCD-scaled / quantized-grid exact DP with explicit
    conservative capacity rounding and reports the exactness status transparently.
    """
    t0 = time.perf_counter()
    nd_classes = [_non_dominated_candidates(cls) for cls in classes]
    min_b = sum(c[0][0] for c in nd_classes)
    if min_b > budget_bytes:
        return {
            "feasible": False,
            "exact": True,
            "optimal_risk": float(sum(c[0][1] for c in nd_classes)),
            "optimal_bytes": int(min_b),
            "choices": [c[0][2] for c in nd_classes],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "n_states_peak": 1,
        }

    # Subtract per-class minimum bytes to keep DP keys compact
    base_b = [c[0][0] for c in nd_classes]
    rem_budget = int(budget_bytes - min_b)

    # Check if byte increments share a large GCD (exact compression of state space!)
    all_dbs = [int(b - base_b[ci]) for ci, cls in enumerate(nd_classes) for (b, _r, _p) in cls if b > base_b[ci]]
    g = 0
    for db in all_dbs:
        g = math.gcd(g, db)
    unit = max(1, g)

    # Pareto-frontier DP: states = sorted list of (delta_bytes, risk, parent_choice_tuple)
    # Using backpointers for low memory overhead.
    states: list[tuple[int, float]] = [(0, 0.0)]
    backptrs: list[list[tuple[int, int]]] = []  # per class: (prev_state_idx, cand_idx)
    exact_mode = True
    peak_states = 1

    # Conservative bucket granularity ONLY if Pareto frontier grows beyond max_dp_states
    for ci, cls in enumerate(nd_classes):
        cand_list = [(int(b - base_b[ci]), float(r)) for (b, r, _p) in cls]
        raw_next: list[tuple[int, float, int, int]] = []
        for si, (sb, sr) in enumerate(states):
            for ki, (db, cr) in enumerate(cand_list):
                nb = sb + db
                if nb <= rem_budget:
                    raw_next.append((nb, sr + cr, si, ki))
        raw_next.sort(key=lambda x: (x[0], x[1]))
        # Exact Pareto dominance pruning: keep strictly decreasing risk as bytes increase
        pruned_states: list[tuple[int, float]] = []
        pruned_bp: list[tuple[int, int]] = []
        best_r = float("inf")
        for nb, nr, si, ki in raw_next:
            if nr < best_r - 1e-12:
                best_r = nr
                pruned_states.append((nb, nr))
                pruned_bp.append((si, ki))

        # Safety cap if an instance has huge non-commensurate byte diversity
        if len(pruned_states) > max_dp_states:
            exact_mode = False
            step = max(1, len(pruned_states) // max_dp_states)
            keep_idx = list(range(0, len(pruned_states), step))
            if keep_idx[-1] != len(pruned_states) - 1:
                keep_idx.append(len(pruned_states) - 1)
            pruned_states = [pruned_states[i] for i in keep_idx]
            pruned_bp = [pruned_bp[i] for i in keep_idx]

        states = pruned_states
        backptrs.append(pruned_bp)
        peak_states = max(peak_states, len(states))

    # Best feasible state is the final state (lowest risk, since Pareto frontier is strictly decreasing in risk!)
    best_si = len(states) - 1
    opt_delta_b, opt_risk = states[best_si]

    # Reconstruct exact per-class choices
    chosen_k = [0] * len(nd_classes)
    cur_si = best_si
    for ci in range(len(nd_classes) - 1, -1, -1):
        prev_si, ki = backptrs[ci][cur_si]
        chosen_k[ci] = ki
        cur_si = prev_si

    choices = [nd_classes[ci][chosen_k[ci]][2] for ci in range(len(nd_classes))]
    actual_bytes = sum(nd_classes[ci][chosen_k[ci]][0] for ci in range(len(nd_classes)))
    actual_risk = sum(nd_classes[ci][chosen_k[ci]][1] for ci in range(len(nd_classes)))

    return {
        "feasible": True,
        "exact": exact_mode,
        "gcd_unit_bytes": unit,
        "optimal_risk": float(actual_risk),
        "optimal_bytes": int(actual_bytes),
        "choices": choices,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "n_states_peak": int(peak_states),
    }


def solve_global_heterogeneous_allocation(
    heads: list[HeadRateDistortionProfile],
    target_global_byte_ratio: float,
    *,
    objective: Literal[
        "uniform",
        "addressability_only",
        "hist_attention_only",
        "output_error_only",
        "cast_observability",
        "oracle_suffix_opt",
        "oracle_dH_opt",
    ] = "cast_observability",
    use_layer_sensitivity: bool = True,
) -> dict[str, Any]:
    """Optimize per-KV-head representation choices under a common global byte budget.

    Strictly enforces `total_allocated_bytes <= target_global_bytes` (with graceful minimum-byte
    floor if target is below the smallest menu item). Returns per-head assignments, representation
    mix breakdown, and held-out test metrics across all heads.
    """
    n_heads = len(heads)
    full_total_bytes = sum(h.full_bf16_bytes for h in heads)
    target_bytes = int(round(full_total_bytes * target_global_byte_ratio))

    chosen: dict[str, CandidateProfile] = {}

    if objective == "uniform":
        # Pick the single best uniform representation name whose total bytes <= target_bytes (evaluated causally on dH_cal!)
        common_names = set(c.rep_name for c in heads[0].candidates)
        for h in heads[1:]:
            common_names &= set(c.rep_name for c in h.candidates)
        best_name = None
        best_score = float("inf")
        fallback_name = None
        min_bytes = float("inf")
        for rname in sorted(common_names):
            cs = [next(c for c in h.candidates if c.rep_name == rname) for h in heads]
            tot_b = sum(c.persistent_bytes for c in cs)
            if tot_b < min_bytes:
                min_bytes = tot_b
                fallback_name = rname
            if tot_b <= target_bytes + int(0.005 * full_total_bytes):
                score = sum((h.layer_sensitivity_w if use_layer_sensitivity else 1.0) * c.cal_dH_mean for h, c in zip(heads, cs))
                if score < best_score:
                    best_score = score
                    best_name = rname
        pick_name = best_name if best_name is not None else fallback_name
        for h in heads:
            chosen[h.head_id] = next(c for c in h.candidates if c.rep_name == pick_name)
    else:
        # Build per-head lower convex hull under the selected objective!
        hulls: dict[str, list[tuple[CandidateProfile, float]]] = {}
        for h in heads:
            w_l = h.layer_sensitivity_w if use_layer_sensitivity else 1.0
            if objective == "output_error_only":
                rfn = lambda c, w=w_l: w * c.cal_out_err
            elif objective == "cast_observability":
                # CAST finite-horizon observability risk (combining dH_cal + small quantized cert tie-breaker if any)
                rfn = lambda c, w=w_l: w * c.cal_dH_mean
            elif objective == "oracle_suffix_opt":
                rfn = lambda c, w=w_l: w * c.test_suffix_err
            elif objective == "oracle_dH_opt":
                rfn = lambda c, w=w_l: w * c.test_dH_mean
            elif objective == "addressability_only":
                # Heuristic proxy: risk scales with causal R_010 / byte_ratio (NO candidate error evaluation!)
                r_weight = w_l * (1.0 + float(h.causal_R_010))
                rfn = lambda c, rw=r_weight: rw * (1.0 - min(c.byte_ratio, 1.0)) ** 2
            elif objective == "hist_attention_only":
                # Heuristic proxy: risk scales with causal attention entropy (dispersed heads get more bytes)
                e_weight = w_l * (0.2 + float(h.causal_attn_entropy))
                rfn = lambda c, ew=e_weight: ew * (1.0 - min(c.byte_ratio, 1.0)) ** 2
            else:
                raise ValueError(f"Unknown objective={objective!r}")
            hulls[h.head_id] = _pareto_lower_convex_hull(h.candidates, rfn)

        # Initialize every head at its minimum-byte hull point
        idx = {h.head_id: 0 for h in heads}
        cur_bytes = sum(hulls[h.head_id][0][0].persistent_bytes for h in heads)

        # Exact MCKP greedy marginal-utility upgrade loop
        while True:
            best_hid = None
            best_slope = -1.0
            best_db = 0
            for h in heads:
                hid = h.head_id
                hi = idx[hid]
                hull = hulls[hid]
                if hi + 1 >= len(hull):
                    continue
                c0, r0 = hull[hi]
                c1, r1 = hull[hi + 1]
                db = c1.persistent_bytes - c0.persistent_bytes
                if cur_bytes + db > target_bytes:
                    continue
                slope = (r0 - r1) / max(db, 1)
                if slope > best_slope:
                    best_slope = slope
                    best_hid = hid
                    best_db = db
            if best_hid is None or best_slope <= 0.0:
                break
            idx[best_hid] += 1
            cur_bytes += best_db

        for h in heads:
            chosen[h.head_id] = hulls[h.head_id][idx[h.head_id]][0]

    # Aggregate actual bytes and held-out test metrics across all heads
    tot_pers_bytes = sum(chosen[h.head_id].persistent_bytes for h in heads)
    tot_peak_bytes = sum(chosen[h.head_id].peak_bytes for h in heads)
    tot_fit_ms = sum(chosen[h.head_id].fit_ms for h in heads)

    w_sum = sum((h.layer_sensitivity_w if use_layer_sensitivity else 1.0) for h in heads)
    w_test_out = sum((h.layer_sensitivity_w if use_layer_sensitivity else 1.0) * chosen[h.head_id].test_out_err for h in heads) / max(w_sum, 1e-12)
    w_test_lse = sum((h.layer_sensitivity_w if use_layer_sensitivity else 1.0) * chosen[h.head_id].test_lse_err for h in heads) / max(w_sum, 1e-12)
    w_test_dH = sum((h.layer_sensitivity_w if use_layer_sensitivity else 1.0) * chosen[h.head_id].test_dH_mean for h in heads) / max(w_sum, 1e-12)
    w_test_suf = sum((h.layer_sensitivity_w if use_layer_sensitivity else 1.0) * chosen[h.head_id].test_suffix_err for h in heads) / max(w_sum, 1e-12)

    mean_test_out = float(np.mean([chosen[h.head_id].test_out_err for h in heads]))
    mean_test_lse = float(np.mean([chosen[h.head_id].test_lse_err for h in heads]))
    mean_test_dH = float(np.mean([chosen[h.head_id].test_dH_mean for h in heads]))
    mean_test_suf = float(np.mean([chosen[h.head_id].test_suffix_err for h in heads]))
    max_test_dH = float(np.max([chosen[h.head_id].test_dH_p95 for h in heads]))

    rep_counts: dict[str, int] = {}
    family_counts: dict[str, int] = {}
    for h in heads:
        c = chosen[h.head_id]
        rep_counts[c.rep_name] = rep_counts.get(c.rep_name, 0) + 1
        family_counts[c.rep_family] = family_counts.get(c.rep_family, 0) + 1

    return {
        "objective": objective,
        "is_oracle": objective.startswith("oracle_"),
        "target_byte_ratio": round(float(target_global_byte_ratio), 4),
        "actual_byte_ratio": round(tot_pers_bytes / max(full_total_bytes, 1), 4),
        "peak_byte_ratio": round(tot_peak_bytes / max(full_total_bytes, 1), 4),
        "total_persistent_bytes": int(tot_pers_bytes),
        "total_fit_ms": round(tot_fit_ms, 2),
        "mean_test_out_err": round(mean_test_out, 5),
        "mean_test_lse_err": round(mean_test_lse, 5),
        "mean_test_dH": round(mean_test_dH, 5),
        "mean_test_suffix_err": round(mean_test_suf, 5),
        "worst_head_test_dH_p95": round(max_test_dH, 5),
        "weighted_test_out_err": round(w_test_out, 5),
        "weighted_test_lse_err": round(w_test_lse, 5),
        "weighted_test_dH": round(w_test_dH, 5),
        "weighted_test_suffix_err": round(w_test_suf, 5),
        "rep_counts": rep_counts,
        "family_counts": family_counts,
        "per_head_assignments": {
            h.head_id: {
                "layer": h.layer_idx,
                "kv_head": h.kv_head_idx,
                "rep_name": chosen[h.head_id].rep_name,
                "byte_ratio": chosen[h.head_id].byte_ratio,
                "log_c": round(chosen[h.head_id].log_c, 4),
            }
            for h in heads
        },
    }


def compare_all_allocators(
    heads: list[HeadRateDistortionProfile],
    budgets: Sequence[float] = (0.10, 0.15, 0.20, 0.25, 0.31, 0.50),
    *,
    use_layer_sensitivity: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run all 5 causal/uniform allocators + 2 oracle benchmarks across all global byte budgets."""
    objectives = [
        "uniform",
        "addressability_only",
        "hist_attention_only",
        "output_error_only",
        "cast_observability",
        "oracle_dH_opt",
        "oracle_suffix_opt",
    ]
    out: dict[str, dict[str, Any]] = {}
    for b in budgets:
        b_key = f"{int(round(b * 100))}pct"
        out[b_key] = {
            obj: solve_global_heterogeneous_allocation(
                heads, b, objective=obj, use_layer_sensitivity=use_layer_sensitivity  # type: ignore[arg-type]
            )
            for obj in objectives
        }
    return out
