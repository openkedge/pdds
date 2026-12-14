#!/usr/bin/env python3
"""Finite-instance mathematical verification for CAST Paper III (Workstreams A & B).

Independently checks every theorem, sharpened inequality, tightness construction,
and counterexample in Workstreams A (selectivity-feature barrier, selective
addressability rank bounds, geometric codes) and B (contribution-weighted merge
law, denominator-only certificates, future-query envelopes, centered Taylor bounds,
projective calibration, and temporal maintenance budgets).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cast3.calibrate import (
    _sublevel_log_c_bounds_for_t,
    build_suffix_mass_grid,
    calibrate_minimax_dH_direct,
    calibrate_minimax_thompson,
    calibrate_safe_conservative,
    eval_dH_pointwise_on_grid,
    exact_thompson_distance,
    exact_thompson_lift_extrema,
)
from cast3.cast_quant import (
    _exact_closed_form_sphere_sup,
    compute_cast_quant_certificate,
    compute_contribution_weighted_certificate,
    fit_block_shared_residual_cB,
    pack_quantized_matrix,
    project_admissible_values,
    unpack_quantized_matrix,
)


def beta_fn(alpha: float, gamma: float) -> float:
    num = (1.0 - gamma) * alpha
    den = num + (1.0 + gamma) * (1.0 - alpha)
    return num / den


def verify_workstream_a(rng: np.random.Generator) -> dict:
    """Verify A2 rank bounds, tightness, A3 geometric constructions & counterexample."""
    results = {}

    # 1. Verify trace-Frobenius, diagonal-rescaled, spectral, and strict-DD rank bounds
    # across randomized low-rank positive kernels and exact softmax attention matrices.
    n_trials = 400
    checks_passed = 0
    max_ratio_quad = 0.0
    max_ratio_diag = 0.0
    max_ratio_spec = 0.0
    dd_checks = 0

    for _ in range(n_trials):
        m = int(rng.integers(4, 24))
        L = m + int(rng.integers(0, 12))
        r_true = int(rng.integers(1, m + 1))

        # Construct a positive rank <= r_true approximate kernel matrix K_hat (m x L)
        # Mix both nonnegative factorizations and signed factorizations whose product > 0.
        if rng.random() < 0.5:
            F = rng.exponential(1.0, size=(m, r_true))
            G = rng.exponential(1.0, size=(L, r_true))
            K_hat = F @ G.T
            nonneg_factors = True
        else:
            # Signed factors shifted by constant mode to keep K_hat > 0
            F = rng.normal(0.0, 0.35, size=(m, max(1, r_true - 1)))
            G = rng.normal(0.0, 0.35, size=(L, max(1, r_true - 1)))
            M_raw = F @ G.T
            shift = max(0.0, -float(M_raw.min())) + 0.1
            K_hat = M_raw + shift
            nonneg_factors = False

        # Add a diagonal boost with matching rank if r_true == m
        if r_true == m and rng.random() < 0.5:
            K_hat[:, :m] += np.eye(m) * float(rng.uniform(5.0, 40.0))

        # Build an "exact" kernel K within relative error gamma of K_hat
        gamma = float(rng.uniform(0.0, 0.45))
        # K_hat in [(1-gamma)K, (1+gamma)K] <=> K in [K_hat/(1+gamma), K_hat/(1-gamma)]
        mult = rng.uniform(1.0 / (1.0 + gamma), 1.0 / (1.0 - gamma), size=K_hat.shape)
        K_exact = K_hat * mult

        # Verify relative error constraint holds
        rel_err = float(np.max(np.abs(K_hat - K_exact) / K_exact))
        assert rel_err <= gamma + 1e-12

        # Compute exact and approximate attention weights on the m witness queries
        P_exact = K_exact / K_exact.sum(axis=1, keepdims=True)
        P_hat = K_hat / K_hat.sum(axis=1, keepdims=True)

        # Diagonal alpha = min_i P_exact[i, i]
        alpha = float(np.min(np.diag(P_exact[:, :m])))
        if alpha <= 0.0:
            continue

        beta = beta_fn(alpha, gamma)
        B = P_hat[:, :m]
        actual_rank = int(np.linalg.matrix_rank(B, tol=1e-10))

        # Check diagonal lower bound B_ii >= beta
        assert float(np.min(np.diag(B))) >= beta - 1e-12

        # Bound 1: Proposed quadratic trace-Frobenius bound
        b_quad = m * (beta ** 2)
        # Bound 2: Diagonal-rescaled Frobenius bound
        b_diag = m * (beta ** 2) / (beta ** 2 + (1.0 - beta) ** 2)
        # Bound 3: Linear-in-beta spectral / Perron-Frobenius bound (valid for signed too!)
        b_spec = m * beta
        # Also verify tr(B_tilde) >= tr(B) >= m * beta
        B_tilde = B / B.sum(axis=1, keepdims=True)
        tr_tilde = float(np.trace(B_tilde))
        assert tr_tilde >= m * beta - 1e-11

        assert actual_rank >= b_quad - 1e-9
        assert actual_rank >= b_diag - 1e-9
        assert actual_rank >= b_spec - 1e-9
        assert actual_rank >= tr_tilde - 1e-9

        # Bound 4: Strict diagonal dominance when beta > 1/2
        if beta > 0.5 + 1e-9:
            assert actual_rank == m
            dd_checks += 1

        max_ratio_quad = max(max_ratio_quad, b_quad / max(actual_rank, 1))
        max_ratio_diag = max(max_ratio_diag, b_diag / max(actual_rank, 1))
        max_ratio_spec = max(max_ratio_spec, b_spec / max(actual_rank, 1))
        checks_passed += 1

    # 2. Verify tightness of r >= R_alpha * beta (block-uniform identical keys, gamma=0)
    tight_cases = []
    for r_blocks in [1, 2, 4, 8]:
        block_size = 5
        m = r_blocks * block_size
        # Block-uniform matrix: each block has equal keys, orthogonal across blocks with large rho
        B_block = np.kron(np.eye(r_blocks), np.ones((block_size, block_size)) / block_size)
        rk = int(np.linalg.matrix_rank(B_block))
        alpha = 1.0 / block_size
        assert rk == r_blocks
        assert abs(m * alpha - rk) < 1e-12
        tight_cases.append({"r_blocks": r_blocks, "m": m, "alpha": alpha, "rank": rk, "bound_linear": m * alpha})

    # 3. Verify pairwise off-diagonal spread refinement: r >= m / (1 + delta*(1-beta)/beta)
    spread_checks = 0
    for m in [10, 20, 40]:
        for alpha in [0.05, 0.1, 0.2, 0.4]:
            # Exact matrix with diagonal alpha and uniform off-diagonal (1-alpha)/(m-1)
            B = np.full((m, m), (1.0 - alpha) / (m - 1))
            np.fill_diagonal(B, alpha)
            rk = int(np.linalg.matrix_rank(B))
            beta = alpha
            delta = (1.0 - beta) / (beta * (m - 1))
            b_spread = m / (1.0 + delta * (1.0 - beta) / beta)
            assert rk >= b_spread - 1e-9
            spread_checks += 1

    # 4. Verify normalized-attention l1 signed-rank bound: r >= m * (alpha - eps)/(1 + eps)
    l1_checks = 0
    for _ in range(100):
        m = int(rng.integers(5, 20))
        alpha = float(rng.uniform(0.2, 0.8))
        P_exact = np.full((m, m), (1.0 - alpha) / (m - 1))
        np.fill_diagonal(P_exact, alpha)
        # Random signed perturbation of row l1 norm <= eps
        E = rng.normal(0.0, 1.0, size=(m, m))
        row_l1 = np.sum(np.abs(E), axis=1, keepdims=True)
        eps = float(rng.uniform(0.01, alpha * 0.8))
        P_hat = P_exact + E * (eps / row_l1)
        rk = int(np.linalg.matrix_rank(P_hat))
        b_l1 = m * (alpha - eps) / (1.0 + eps)
        assert rk >= b_l1 - 1e-9
        l1_checks += 1

    # 5. Verify A3 geometric constructions:
    # (a) Orthogonal dictionary
    d_orth = 64
    rho_orth = 6.0
    alpha_orth = 0.5
    m_orth = min(d_orth, 1 + int(math.floor(((1.0 - alpha_orth) / alpha_orth) * math.exp(rho_orth))))
    K_orth = np.eye(m_orth)
    Q_orth = rho_orth * np.eye(m_orth)
    scores_orth = Q_orth @ K_orth.T
    scores_orth -= scores_orth.max(axis=1, keepdims=True)
    P_orth = np.exp(scores_orth)
    P_orth /= P_orth.sum(axis=1, keepdims=True)
    R_orth = int(np.sum(np.max(P_orth, axis=0) >= alpha_orth - 1e-12))
    assert R_orth == m_orth

    # (b) Low-coherence spherical / Rademacher code with m > d
    d_lc = 32
    m_lc = 128  # 4x larger than d_k!
    # Sample Rademacher code and verify empirical coherence mu
    U = rng.choice([-1.0, 1.0], size=(m_lc, d_lc)) / math.sqrt(d_lc)
    gram = U @ U.T
    np.fill_diagonal(gram, -np.inf)
    mu_emp = float(np.max(gram))
    # Choose rho to achieve alpha = 0.25 for all m_lc positions
    alpha_lc = 0.25
    rho_lc = math.log((m_lc - 1) * alpha_lc / (1.0 - alpha_lc)) / (1.0 - mu_emp) + 0.05
    scores_lc = (rho_lc * U) @ U.T
    scores_lc -= scores_lc.max(axis=1, keepdims=True)
    P_lc = np.exp(scores_lc)
    P_lc /= P_lc.sum(axis=1, keepdims=True)
    min_diag_lc = float(np.min(np.diag(P_lc)))
    R_lc = int(np.sum(np.diag(P_lc) >= alpha_lc))
    assert R_lc == m_lc

    # (c) Counterexample: arbitrarily high single-query selectivity with exact rank 2
    L_ce = 500
    rho_ce = 12.0
    k_ce = np.zeros((L_ce, 4))
    k_ce[0, 0] = rho_ce  # single selective key; remaining L-1 keys at 0
    q_probes = np.array([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    S_ce = q_probes @ k_ce.T
    K_ce = np.exp(S_ce)
    P_ce = K_ce / K_ce.sum(axis=1, keepdims=True)
    single_sel = float(P_ce[0, 0])
    exact_kernel_rank_ce = int(np.linalg.matrix_rank(K_ce))
    assert single_sel > 0.996
    assert exact_kernel_rank_ce == 2

    # (d) Corrected bounded-domain sharpness at alpha = (1 + gamma)/2 for arbitrary gamma in [0, 1):
    # Exact finite bounded construction: L = 2 keys k = +/- theta * e_1, Q = {+e_1, -e_1},
    # theta = 0.5 * log((1+gamma)/(1-gamma)). Attains exact p = (1+gamma)/2 on compact ball,
    # R_{(1+gamma)/2} = 2, while rank-1 positive kernel K_hat = sqrt(1 - gamma^2) achieves exact rel err gamma!
    bounded_sharp_checks = []
    for gamma_s in (0.0, 0.2, 0.5, 0.8):
        theta_s = 0.5 * math.log((1.0 + gamma_s) / (1.0 - gamma_s))
        K_s = np.array([[math.exp(theta_s), math.exp(-theta_s)], [math.exp(-theta_s), math.exp(theta_s)]])
        P_s = K_s / K_s.sum(axis=1, keepdims=True)
        K_hat_s = np.full((2, 2), math.sqrt(1.0 - gamma_s * gamma_s))
        rel_err_s = float(np.max(np.abs(K_hat_s - K_s) / K_s))
        assert abs(float(np.min(np.diag(P_s))) - 0.5 * (1.0 + gamma_s)) < 1e-12
        assert abs(rel_err_s - gamma_s) < 1e-12
        assert int(np.linalg.matrix_rank(K_hat_s)) == 1
        bounded_sharp_checks.append({"gamma": gamma_s, "theta": round(theta_s, 4), "R": 2, "rank": 1})

    # Also verify bounded-domain finite-rho integer tightness for r >= 2 blocks (strictly alpha < 1/k!):
    # r = 4 blocks of k = 2 identical keys on bounded ball ||q|| <= rho:
    r_pairs, k_blk = 4, 2
    alpha_bdd = 0.45  # in ((4-1)/(4*2)=0.375, 0.5) => ceil(8 * 0.45) = 4!
    rho_bdd = math.log(k_blk * (r_pairs - 1) * alpha_bdd / (1.0 - k_blk * alpha_bdd)) + 1e-6
    K_bdd_keys = np.repeat(np.eye(r_pairs), k_blk, axis=0)          # [8, 4]
    Q_bdd_q = rho_bdd * np.repeat(np.eye(r_pairs), k_blk, axis=0)   # [8, 4], norm == rho_bdd < inf
    S_bdd = Q_bdd_q @ K_bdd_keys.T
    P_bdd = np.exp(S_bdd - S_bdd.max(axis=1, keepdims=True))
    P_bdd /= P_bdd.sum(axis=1, keepdims=True)
    # Note: strictly < 0.5 on bounded domain!
    assert float(np.max(P_bdd)) < 0.5
    assert float(np.min(np.diag(P_bdd))) >= alpha_bdd
    # The coordinate axes witness the threshold, not necessarily its maximum.
    direction = np.eye(r_pairs)[0] - np.ones(r_pairs) / r_pairs
    scores = K_bdd_keys @ (rho_bdd * direction / np.linalg.norm(direction))
    p_centered = float(np.exp(scores[0]) / np.exp(scores).sum())
    assert p_centered > float(np.max(P_bdd)) and p_centered < 1 / k_blk
    R_bdd = int(np.sum(np.max(P_bdd, axis=0) >= alpha_bdd))
    rank_bdd = int(np.linalg.matrix_rank(np.exp(S_bdd - S_bdd.max(axis=1, keepdims=True))))
    assert R_bdd == r_pairs * k_blk and rank_bdd == r_pairs and rank_bdd == math.ceil(R_bdd * alpha_bdd)

    results = {
        "random_matrix_trials": checks_passed,
        "strict_dd_trials": dd_checks,
        "max_bound_to_rank_quad": round(max_ratio_quad, 6),
        "max_bound_to_rank_diag": round(max_ratio_diag, 6),
        "max_bound_to_rank_spec": round(max_ratio_spec, 6),
        "tight_block_cases": len(tight_cases),
        "spread_refinement_checks": spread_checks,
        "l1_signed_rank_checks": l1_checks,
        "a2_boundary_alpha_half_sharpness": {
            "exact_bounded_r1_gamma_sweep": bounded_sharp_checks,
            "bounded_r4_k2_alpha_045": {"rho": round(rho_bdd, 4), "R_0.45": R_bdd, "exact_rank": rank_bdd, "centered_witness": round(p_centered, 6), "max_p_strictly_lt_half": round(float(np.max(P_bdd)), 6)},
        },
        "a3_orthogonal": {"d": d_orth, "rho": rho_orth, "alpha": alpha_orth, "R_alpha": R_orth},
        "a3_low_coherence": {
            "d": d_lc, "m": m_lc, "mu_emp": round(mu_emp, 4),
            "rho": round(rho_lc, 4), "alpha": alpha_lc,
            "min_diag": round(min_diag_lc, 4), "R_alpha": R_lc,
        },
        "a3_high_selectivity_rank2_counterexample": {
            "L": L_ce, "rho": rho_ce, "single_query_selectivity": round(single_sel, 6),
            "exact_kernel_rank": exact_kernel_rank_ce,
        },
    }
    return results


def verify_workstream_b(rng: np.random.Generator) -> dict:
    """Verify B1 contribution-weighted merge, B2 envelopes & counterexamples,
    B3 centered Taylor bounds, and B4 projective calibration & temporal drift."""

    # 1. B1: Contribution-weighted merge law + denominator-only 3-tier exact box bound
    b1_trials = 500
    max_gap_exact_vs_b1 = -1.0
    max_gap_b1_vs_denom = -1.0
    max_improvement_over_maxlaw = 0.0

    for _ in range(b1_trials):
        B = 3
        dv = 8
        M = 1.0
        # Draw admissible states S_b = (N_b, D_b) and perturbed S_hat_b with local Thompson errors tau_b
        D_hat = rng.uniform(0.1, 10.0, size=B)
        # Random normalized outputs F_hat in ball of radius M
        F_hat = rng.normal(0.0, 1.0, size=(B, dv))
        F_hat = F_hat / np.linalg.norm(F_hat, axis=1, keepdims=True) * rng.uniform(0.0, M, size=(B, 1))
        N_hat = D_hat[:, None] * F_hat

        # Local tau budgets: tier 0 exact (tau=0), tier 1 moderate, tier 2 larger
        tau_b = np.array([0.0, float(rng.uniform(0.01, 0.3)), float(rng.uniform(0.1, 1.5))])
        tau_b.sort()

        # Construct true S_b = (N_b, D_b) satisfying e^{-tau_b} P_hat_b <= P_b <= e^{tau_b} P_hat_b
        # A clean way: scale D_b by exp(s_b) with |s_b| <= tau_b/2 and perturb F_b slightly,
        # then compute exact local tau_b_actual on a dense bank of unit directions u!
        U_bank = rng.normal(0.0, 1.0, size=(200, dv))
        U_bank /= np.linalg.norm(U_bank, axis=1, keepdims=True)
        # Add coordinate axes and difference directions
        U_bank = np.vstack([U_bank, np.eye(dv), -np.eye(dv), np.zeros((1, dv))])

        D_true = np.zeros(B)
        N_true = np.zeros((B, dv))
        tau_actual = np.zeros(B)
        for b in range(B):
            if tau_b[b] == 0.0:
                D_true[b] = D_hat[b]
                N_true[b] = N_hat[b]
                tau_actual[b] = 0.0
            else:
                # Apply bounded distortion
                scale = math.exp(float(rng.uniform(-0.7 * tau_b[b], 0.7 * tau_b[b])))
                D_true[b] = D_hat[b] * scale
                perturb = rng.normal(0.0, 1.0, size=dv)
                perturb = perturb / np.linalg.norm(perturb) * min(0.25 * tau_b[b], 0.4)
                F_b = F_hat[b] + perturb
                nrm = float(np.linalg.norm(F_b))
                if nrm > M:
                    F_b = F_b * (M / nrm)
                N_true[b] = D_true[b] * F_b
                P_b = D_true[b] + (U_bank @ N_true[b]) / (2.0 * M)
                P_hb = D_hat[b] + (U_bank @ N_hat[b]) / (2.0 * M)
                tau_actual[b] = float(np.max(np.abs(np.log(P_b / P_hb))))

        # Evaluate merged P and P_hat across U_bank
        P_blocks = D_true[:, None] + (N_true @ U_bank.T) / (2.0 * M)       # (B, nU)
        Ph_blocks = D_hat[:, None] + (N_hat @ U_bank.T) / (2.0 * M)        # (B, nU)
        P_tot = P_blocks.sum(axis=0)
        Ph_tot = Ph_blocks.sum(axis=0)
        tau_merged = float(np.max(np.abs(np.log(P_tot / Ph_tot))))

        # B1 contribution-weighted bound
        pi_hat = Ph_blocks / Ph_tot[None, :]                                # (B, nU)
        b1_bound = float(np.max(np.log(np.sum(pi_hat * np.exp(tau_actual)[:, None], axis=0))))

        # B1 denominator-only exact box-vertex bound (no u optimization!)
        w_hat = D_hat / D_hat.sum()
        order = np.argsort(-tau_actual)  # descending
        w_ord = w_hat[order]
        e_ord = np.exp(tau_actual[order])
        box_vals = []
        for k in range(B + 1):
            mult_s = np.ones(B)
            mult_s[:k] = 3.0
            box_vals.append(float(np.sum(mult_s * w_ord * e_ord) / np.sum(mult_s * w_ord)))
        denom_box_bound = math.log(max(box_vals))
        max_law = float(np.max(tau_actual))

        assert tau_merged <= b1_bound + 1e-11
        assert b1_bound <= denom_box_bound + 1e-11
        assert denom_box_bound <= max_law + 1e-11

        max_gap_exact_vs_b1 = max(max_gap_exact_vs_b1, tau_merged - b1_bound)
        max_gap_b1_vs_denom = max(max_gap_b1_vs_denom, b1_bound - denom_box_bound)
        if denom_box_bound > 1e-9:
            max_improvement_over_maxlaw = max(max_improvement_over_maxlaw, max_law / denom_box_bound)

    # 2. B2: Verify ellipsoidal support function + delayed-needle counterexample
    d = 16
    mu_q = rng.normal(0.0, 0.5, size=d)
    A = rng.normal(0.0, 0.5, size=(d, d))
    Sigma = A @ A.T + 0.5 * np.eye(d)
    L_chol = np.linalg.cholesky(Sigma)
    kappa = 2.5
    r_vec = rng.normal(0.0, 1.0, size=d)
    # Analytical support over ellipsoid Q_ell = {mu_q + kappa L_chol z : ||z||_2 <= 1}
    sup_analytic = float(mu_q @ r_vec + kappa * np.linalg.norm(L_chol.T @ r_vec))
    inf_analytic = float(mu_q @ r_vec - kappa * np.linalg.norm(L_chol.T @ r_vec))
    # Monte Carlo + boundary maximizer check
    Z = rng.normal(0.0, 1.0, size=(5000, d))
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    Q_samp = mu_q[None, :] + kappa * (Z @ L_chol.T)
    scores_samp = Q_samp @ r_vec
    assert float(scores_samp.max()) <= sup_analytic + 1e-10
    assert float(scores_samp.min()) >= inf_analytic - 1e-10
    # Attained exactly at z* = L_chol^T r / ||L_chol^T r||
    z_star = (L_chol.T @ r_vec) / np.linalg.norm(L_chol.T @ r_vec)
    q_star = mu_q + kappa * (L_chol @ z_star)
    assert abs(float(q_star @ r_vec) - sup_analytic) < 1e-11

    # B2 Counterexample: Delayed needle
    T_hist = 1000
    rho_n = 12.0
    # Historical queries along e_1, keys: 999 at e_1 (v=+1), 1 needle at e_2 (v=-1)
    hist_needle_weight = 1.0 / ((T_hist - 1) * math.exp(rho_n) + 1.0)
    future_needle_weight = math.exp(rho_n) / (math.exp(rho_n) + (T_hist - 1))
    # True output at future query rho*e_2 vs evicted output (+1)
    true_out = future_needle_weight * (-1.0) + (1.0 - future_needle_weight) * (+1.0)
    evict_err = abs(1.0 - true_out)
    assert hist_needle_weight < 1e-7
    assert evict_err > 1.98

    # 3. B3: Verify tightened Taylor relative error bound: |e^x - T_p(x)|/e^x <= e^{rho} rho^{p+1}/(p+1)!
    taylor_checks = 0
    max_taylor_ratio = 0.0
    for rho in [0.1, 0.25, 0.5, 1.0, 2.0, 3.0]:
        xs = np.linspace(-rho, rho, 501)
        for p in range(0, 10):
            # Evaluate T_p(x)
            Tp = np.zeros_like(xs)
            term = np.ones_like(xs)
            for k in range(p + 1):
                if k > 0:
                    term = term * xs / k
                Tp += term
            rel = np.abs(np.exp(xs) - Tp) / np.exp(xs)
            bound = math.exp(rho) * (rho ** (p + 1)) / math.factorial(p + 1)
            assert float(np.max(rel)) <= bound + 1e-12
            # Also check positive side [0, rho] has NO e^{rho} factor: <= rho^{p+1}/(p+1)!
            rel_pos = rel[xs >= 0.0]
            bound_pos = (rho ** (p + 1)) / math.factorial(p + 1)
            assert float(np.max(rel_pos)) <= bound_pos + 1e-12
            max_taylor_ratio = max(max_taylor_ratio, float(np.max(rel)) / bound)
            taylor_checks += 1

    # 4. B4: Verify minimax scalar projective calibration & sampled calibration counterexample
    b4_checks = 0
    for _ in range(200):
        h = rng.uniform(-1.5, 2.5, size=200)
        h_sup, h_inf = float(h.max()), float(h.min())
        log_c_star = 0.5 * (h_sup + h_inf)
        opt_tau = float(np.max(np.abs(h - log_c_star)))
        assert abs(opt_tau - 0.5 * (h_sup - h_inf)) < 1e-12
        # Check no random shift beats log_c_star
        for shift in rng.uniform(-2.0, 3.0, size=20):
            assert float(np.max(np.abs(h - shift))) >= opt_tau - 1e-12
        b4_checks += 1

    # Sampled calibration counterexample
    h_full = np.array([0.0, 0.1, 0.2, -1.0])  # first 3 are Q_cal, 4th is unseen tail query
    uncal_tau = float(np.max(np.abs(h_full)))            # 1.0
    log_c_cal = 0.5 * (float(h_full[:3].max()) + float(h_full[:3].min()))  # +0.1
    sampled_cal_tau = float(np.max(np.abs(h_full - log_c_cal)))            # 1.1 > 1.0!
    assert sampled_cal_tau > uncal_tau

    # Kernel-level calibration improvement: 1/2 log((1+gamma)/(1-gamma)) < -log(1-gamma)
    for gamma in [0.05, 0.2, 0.5, 0.8, 0.95]:
        tau_uncal = -math.log(1.0 - gamma)
        tau_cal = 0.5 * math.log((1.0 + gamma) / (1.0 - gamma))
        assert tau_cal < tau_uncal

    # Temporal maintenance: dyadic schedule sum_{l=1}^K 6*tau*/(pi^2 l^2) < tau*
    tau_star = 0.1
    dyadic_sum = sum(6.0 * tau_star / (math.pi ** 2 * (l ** 2)) for l in range(1, 1000))
    assert dyadic_sum < tau_star

    return {
        "b1_merge_trials": b1_trials,
        "b1_max_exact_minus_bound": float(max_gap_exact_vs_b1),
        "b1_max_b1_minus_denom_box": float(max_gap_b1_vs_denom),
        "b1_max_gain_over_maxlaw_factor": round(max_improvement_over_maxlaw, 3),
        "b2_ellipsoid_support_exact": True,
        "b2_delayed_needle_counterexample": {
            "hist_weight": hist_needle_weight,
            "future_weight": round(future_needle_weight, 6),
            "eviction_output_error": round(evict_err, 6),
        },
        "b3_taylor_checks": taylor_checks,
        "b3_max_rel_to_bound_ratio": round(max_taylor_ratio, 6),
        "b4_calibration_checks": b4_checks,
        "b4_sampled_cal_worsens_counterexample": {
            "uncalibrated_tau": uncal_tau,
            "sampled_calibrated_tau": round(sampled_cal_tau, 4),
        },
        "b4_dyadic_schedule_sum_for_tau_0.1": round(dyadic_sum, 6),
    }


def verify_workstream_c(rng: np.random.Generator) -> dict:
    """Verify Workstream C Theorems C1 (exact closed-form Thompson calibration) and
    C2 (quasiconvexity, bracket containment, Citardauq sublevel sets, flat-plateau global optimality)."""
    # 1. Theorem C1: Exact closed-form positive-lift extrema vs dense unit-ball sampling
    c1_trials = 120
    max_c1_err = 0.0
    for _ in range(c1_trials):
        n_q = int(rng.integers(4, 16))
        d_v = int(rng.integers(2, 10))
        M = float(rng.uniform(0.5, 4.0))
        F_t = rng.normal(0.0, 1.0, size=(n_q, d_v))
        F_t = F_t / np.linalg.norm(F_t, axis=1, keepdims=True) * rng.uniform(0.0, M, size=(n_q, 1))
        F_h = rng.normal(0.0, 1.0, size=(n_q, d_v))
        F_h = F_h / np.linalg.norm(F_h, axis=1, keepdims=True) * rng.uniform(0.0, M, size=(n_q, 1))
        lD_t = rng.uniform(-5.0, 10.0, size=n_q)
        lD_h = lD_t - rng.uniform(-2.0, 3.0, size=n_q)

        h_max, h_min = exact_thompson_lift_extrema(F_t, lD_t, F_h, lD_h, M)

        # Compare against 3000 random unit vectors + exact analytical maximizer direction (a - r b)
        U = rng.normal(0.0, 1.0, size=(3000, d_v))
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        for i in range(n_q):
            a = F_t[i] / (2.0 * M)
            b = F_h[i] / (2.0 * M)
            r_ab = math.exp(h_max[i] - (lD_t[i] - lD_h[i]))
            r_ba = math.exp(-(h_min[i] - (lD_t[i] - lD_h[i])))
            dir_max = a - r_ab * b
            dir_min = b - r_ba * a
            extras = [np.zeros(d_v)]
            if np.linalg.norm(dir_max) > 1e-12:
                extras.append(dir_max / np.linalg.norm(dir_max))
            if np.linalg.norm(dir_min) > 1e-12:
                extras.append(dir_min / np.linalg.norm(dir_min))
            U_all = np.vstack([U, extras])
            ratios = (1.0 + U_all @ a) / (1.0 + U_all @ b)
            emp_max = (lD_t[i] - lD_h[i]) + math.log(float(np.max(ratios)))
            emp_min = (lD_t[i] - lD_h[i]) + math.log(float(np.min(ratios)))
            assert emp_max <= h_max[i] + 1e-11
            assert emp_min >= h_min[i] - 1e-11
            max_c1_err = max(max_c1_err, abs(h_max[i] - emp_max), abs(h_min[i] - emp_min))

        # Verify calibrate_minimax_thompson achieves global minimum over u = log c
        res_t = calibrate_minimax_thompson(F_t, lD_t, F_h, lD_h, M)
        tau_opt = float(np.max(exact_thompson_distance(F_t, lD_t, F_h, lD_h + res_t.log_c, M)))
        assert abs(tau_opt - res_t.objective_value) < 1e-11
        for du in [-0.5, -0.05, 0.05, 0.5]:
            tau_pert = float(np.max(exact_thompson_distance(F_t, lD_t, F_h, lD_h + res_t.log_c + du, M)))
            assert tau_pert >= tau_opt - 1e-11

    # 2. Theorem C2: Quasiconvexity, Citardauq sublevel sets, flat plateaus, and global optimality
    c2_trials = 100
    flat_plateau_count = 0
    max_c2_gap_vs_grid = 0.0
    quasiconvex_violations = 0
    for trial in range(c2_trials):
        n_q = int(rng.integers(5, 20))
        d_v = int(rng.integers(2, 8))
        M = float(rng.uniform(0.5, 3.0))
        F_t = rng.normal(0.0, 1.0, size=(n_q, d_v))
        F_t = F_t / np.linalg.norm(F_t, axis=1, keepdims=True) * rng.uniform(0.0, M, size=(n_q, 1))
        F_h = rng.normal(0.0, 1.0, size=(n_q, d_v))
        F_h = F_h / np.linalg.norm(F_h, axis=1, keepdims=True) * rng.uniform(0.0, M, size=(n_q, 1))
        # Force boundary A = 0 (||F_hat|| = M) on 20% of trials and flat plateau on 20% of trials
        if trial % 5 == 0:
            F_h[0] = F_h[0] / np.linalg.norm(F_h[0]) * M
        if trial % 5 == 1:
            # Make query 0 have huge current error e = 1.9 M so e_max creates a wide flat plateau!
            F_t[0] = np.zeros(d_v); F_t[0, 0] = 0.95 * M
            F_h[0] = np.zeros(d_v); F_h[0, 0] = -0.95 * M

        lD_t = rng.uniform(0.0, 12.0, size=n_q)
        lD_h = lD_t - rng.uniform(-1.5, 3.5, size=n_q)
        # Discrete attainable grid with 12 masses per query (including s = 0 via -inf)
        s_offsets = rng.uniform(-4.0, 6.0, size=(n_q, 11))
        log_s_grid = np.concatenate([np.full((n_q, 1), -np.inf), lD_t[:, None] + s_offsets], axis=1)

        res_dh = calibrate_minimax_dH_direct(F_t, lD_t, F_h, lD_h, M, log_s_grid=log_s_grid)
        if res_dh.is_flat_plateau:
            flat_plateau_count += 1

        # Verify bracket containment: log_c in [min(delta), max(delta)]
        delta = lD_t - lD_h
        assert float(np.min(delta)) - 1e-9 <= res_dh.log_c <= float(np.max(delta)) + 1e-9

        # Brute-force 600-point grid sweep across [min(delta) - 2, max(delta) + 2]
        u_grid = np.linspace(float(np.min(delta)) - 2.0, float(np.max(delta)) + 2.0, 600)
        vals_u = np.array([
            float(np.max(eval_dH_pointwise_on_grid(F_t, lD_t, F_h, lD_h, log_s_grid, M, log_c=float(u))))
            for u in u_grid
        ])
        best_grid = float(np.min(vals_u))
        # Exact solver must be <= brute-force grid minimum (up to solver tol)
        assert res_dh.objective_value <= best_grid + 1e-7
        max_c2_gap_vs_grid = max(max_c2_gap_vs_grid, max(0.0, res_dh.objective_value - best_grid))

        # Verify quasiconvexity numerically: for 10 random thresholds t, {u : f(u) <= t} is contiguous!
        for q_t in np.linspace(0.05, 0.95, 10):
            t_thr = float(np.quantile(vals_u, q_t))
            mask = vals_u <= t_thr + 1e-12
            if np.any(mask):
                idx = np.where(mask)[0]
                if idx[-1] - idx[0] + 1 != idx.size:
                    quasiconvex_violations += 1

    assert quasiconvex_violations == 0

    # 3. Pass 2 Theorem C3 (Safe CAST-Calibrate): pointwise monotonicity on deficit & surplus + fixed-suffix counterexample
    c3_deficit_trials = 200
    c3_surplus_trials = 200
    c3_violations = 0
    for sign_mode in ("deficit", "surplus"):
        n_tr = c3_deficit_trials if sign_mode == "deficit" else c3_surplus_trials
        for _ in range(n_tr):
            n_q = int(rng.integers(4, 16))
            d_v = int(rng.integers(2, 8))
            M = float(rng.uniform(0.5, 3.0))
            F_t = rng.normal(0.0, 1.0, size=(n_q, d_v))
            F_t = F_t / np.linalg.norm(F_t, axis=1, keepdims=True) * rng.uniform(0.0, M, size=(n_q, 1))
            F_h = rng.normal(0.0, 1.0, size=(n_q, d_v))
            F_h = F_h / np.linalg.norm(F_h, axis=1, keepdims=True) * rng.uniform(0.0, M, size=(n_q, 1))
            lD_t = rng.uniform(0.0, 10.0, size=n_q)
            if sign_mode == "deficit":
                h = rng.uniform(0.15, 3.0, size=n_q)  # h_min > 0
                lD_h = lD_t - h
                h_bound = float(np.min(h))
                u1 = float(rng.uniform(0.0, h_bound))
                u2 = float(rng.uniform(u1, h_bound))
            else:
                h = -rng.uniform(0.15, 3.0, size=n_q)  # h_max < 0
                lD_h = lD_t - h
                h_bound = float(np.max(h))
                u1 = float(rng.uniform(h_bound, 0.0))
                u2 = float(rng.uniform(h_bound, u1))

            # Check monotonicity at 50 suffix masses per query (including s = 0)
            log_s = np.concatenate([np.full((n_q, 1), -np.inf), lD_t[:, None] + rng.uniform(-6.0, 6.0, size=(n_q, 49))], axis=1)
            # Pointwise check at EVERY (q, s) individually (stronger than max over s!)
            for j_s in range(log_s.shape[1]):
                ls_col = log_s[:, j_s : j_s + 1]
                v0 = eval_dH_pointwise_on_grid(F_t, lD_t, F_h, lD_h, ls_col, M, log_c=0.0)
                v1 = eval_dH_pointwise_on_grid(F_t, lD_t, F_h, lD_h, ls_col, M, log_c=u1)
                v2 = eval_dH_pointwise_on_grid(F_t, lD_t, F_h, lD_h, ls_col, M, log_c=u2)
                if np.any(v1 > v0 + 1e-11) or np.any(v2 > v1 + 1e-11):
                    c3_violations += 1
            # Verify calibrate_safe_conservative lands exactly at h_bound
            res_safe = calibrate_safe_conservative(lD_t, lD_h, shrinkage=1.0)
            assert abs(res_safe.log_c - h_bound) < 1e-12
    assert c3_violations == 0

    # Explicit 1D counterexample: fixed non-adversarial suffix error CAN increase even as worst-case STRICTLY drops!
    # M=1, D_S=2, D_hat=1, F_S=+1/2, F_hat=-1/2, s=1, F_X=+1:
    #   c=1: F_{S+X}=2/3, F_{Shat+X}=1/4 -> fixed err 5/12; worst-case (F_X=-1) = 3/4.
    #   c=2: F_{S+X}=2/3, F_{2Shat+X}=0  -> fixed err 2/3 (+60% worse); worst-case = 2/3 (strictly lower!).
    def example_error(scale, suffix):
        a, b = 2 / 3, scale / (scale + 1)
        return abs(a * 0.5 - b * (-0.5) + (b - a) * suffix)
    fixed_err_c1, fixed_err_c2 = (example_error(c, 1) for c in (1, 2))
    worst = [max(example_error(c, g) for g in (-1, 1)) for c in (1, 2)]
    np.testing.assert_allclose([fixed_err_c1, fixed_err_c2, *worst], [5 / 12, 2 / 3, 3 / 4, 2 / 3])

    # Publication Pass 2: Scalar hidden-mass example (Section 2)
    # d_v=1, M=1, F_S=F_hat=+1 (e=0), D_S=1, D_hat=10, common suffix D_X=3, v_X=-1
    scalar_e0 = abs(1.0 - 1.0)
    scalar_post_S = (1.0 * 1.0 + 3.0 * (-1.0)) / (1.0 + 3.0)
    scalar_post_Shat = (10.0 * 1.0 + 3.0 * (-1.0)) / (10.0 + 3.0)
    scalar_post_err = abs(scalar_post_S - scalar_post_Shat)
    assert scalar_e0 == 0.0 and abs(scalar_post_err - 27.0 / 26.0) < 1e-12

    # Publication Pass 2: Calibration edge cases (H=0 / s=0 constant, A=0 B>0 linear, A=0 B=0 flat plateau, t<ae empty)
    # (a) s=0 => phi_{q,0}(c) == e(q) independent of c
    F_t0 = np.array([[0.3, -0.4]])
    F_h0 = np.array([[-0.2, 0.5]])
    lD_t0 = np.array([2.0])
    lD_h0 = np.array([0.5])
    vals_s0 = [float(eval_dH_pointwise_on_grid(F_t0, lD_t0, F_h0, lD_h0, np.array([[-np.inf]]), 1.0, log_c=lc)[0])
               for lc in (-5.0, 0.0, 1.5, 5.0)]
    e0_exact = float(np.linalg.norm(F_t0 - F_h0))
    assert all(abs(v - e0_exact) < 1e-12 for v in vals_s0)

    # (b) A=0, B_plus=0 flat optimal plateau along extreme-norm ray (F_hat = +M e1, F_t = -M e1, s>0, t = a*e)
    # Wait: Delta_F = F_t - F_hat = -2M e1, so <Delta_F, F_hat> = -2M^2 = -e*M, giving B_- = M*t + a*(-e*M) = 0 at t=a*e!
    M_edge = 1.0
    a_edge = 0.5
    F_t_edge = np.array([-1.0])
    F_h_edge = np.array([1.0])
    e_edge = 2.0
    t_edge = a_edge * e_edge  # 1.0
    # For b = a - delta with delta in [0, a] <= t/M = 1.0:
    # psi(a - delta) = |a*(-1) - (a-delta)*(+1)| + 1*delta = |-2a + delta| + delta = (2a - delta) + delta = 2a = t_edge!
    for d_test in (0.0, 0.1, 0.25, 0.5):
        b_test = a_edge - d_test
        psi_val = abs(a_edge * F_t_edge[0] - b_test * F_h_edge[0]) + M_edge * abs(a_edge - b_test)
        assert abs(psi_val - t_edge) < 1e-12

    # (c) Geometric-mean suffix mass s* = sqrt(D_S * D_hat) maximizes |a-b|, NOT necessarily full phi_{q,s}(1)!
    # Witness: D_S=10, D_hat=1 (s*=sqrt(10)=3.162), F_S=+0.9, F_hat=-0.9, M=1.0 -> maximizer is at s=0 (phi=1.80) > phi(s*)=1.464!
    phi_at_0 = abs(1.0 * 0.9 - 1.0 * (-0.9))
    s_gm = math.sqrt(10.0 * 1.0)
    a_gm, b_gm = 10.0 / (10.0 + s_gm), 1.0 / (1.0 + s_gm)
    phi_at_gm = abs(a_gm * 0.9 - b_gm * (-0.9)) + 1.0 * abs(a_gm - b_gm)
    assert phi_at_0 > phi_at_gm + 0.3

    # Audit 5-point analytical grid {0} U {log_smax, log_s*, log_s*-0.5, log_smax-1.0} vs dense 400-pt continuous max
    grid_ratios = []
    for _ in range(500):
        dv = 8
        M_g = float(rng.uniform(0.5, 3.0))
        ft = rng.normal(0.0, 1.0, size=dv); ft = ft / np.linalg.norm(ft) * float(rng.uniform(0.0, M_g))
        fh = rng.normal(0.0, 1.0, size=dv); fh = fh / np.linalg.norm(fh) * float(rng.uniform(0.0, M_g))
        lDt = float(rng.uniform(1.0, 12.0))
        lDh = lDt + float(rng.uniform(-2.5, 2.5))
        ls_max = lDt + float(rng.uniform(-1.0, 5.0))
        ls_star = min(ls_max, 0.5 * (lDt + lDh))
        def _phi(ls):
            if ls == -np.inf:
                return float(np.linalg.norm(ft - fh))
            at = 1.0 / (1.0 + math.exp(ls - lDt))
            ah = 1.0 / (1.0 + math.exp(ls - lDh))
            return float(np.linalg.norm(at * ft - ah * fh)) + M_g * abs(at - ah)
        grid5 = max(_phi(x) for x in (-np.inf, ls_max, ls_star, ls_star - 0.5, ls_max - 1.0))
        dense_ls = np.concatenate([[-np.inf], np.linspace(min(lDt, lDh) - 6.0, ls_max, 400)])
        dense_max = max(_phi(float(x)) for x in dense_ls)
        grid_ratios.append(grid5 / max(dense_max, 1e-12))

    return {
        "c1_thompson_closed_form_trials": c1_trials,
        "c1_max_err_vs_ball_sampling": float(max_c1_err),
        "c2_dH_direct_trials": c2_trials,
        "c2_flat_plateau_cases_solved": flat_plateau_count,
        "c2_max_gap_above_brute_grid": float(max_c2_gap_vs_grid),
        "c2_quasiconvexity_violations": quasiconvex_violations,
        "c3_safe_monotonicity_trials": c3_deficit_trials + c3_surplus_trials,
        "c3_pointwise_violations": c3_violations,
        "c3_fixed_suffix_counterexample": {"err_c1": round(fixed_err_c1, 6), "err_c2_exact_mass": round(fixed_err_c2, 6)},
        "pub2_scalar_hidden_mass_example": {"e0": scalar_e0, "post_append_err": round(scalar_post_err, 6)},
        "pub2_calib_edge_cases_passed": True,
        "pub2_geom_mean_not_phi_maximizer": {"phi_at_0": round(phi_at_0, 4), "phi_at_sqrt_DD": round(phi_at_gm, 4)},
        "pub2_5pt_grid_vs_dense_min_ratio": round(float(min(grid_ratios)), 5),
        "pub2_5pt_grid_vs_dense_mean_ratio": round(float(np.mean(grid_ratios)), 5),
    }


def verify_workstream_d_quant(rng: np.random.Generator) -> dict:
    """Verify Pass 2 Theorem D1 (CAST-Quant certificate + exact sharpness), D2 (c_B), and packed bit storage."""
    # 1. Theorem D1 certificate validity over 200 random quantized states
    d1_trials = 200
    d1_violations = 0
    max_ratio = 0.0
    for _ in range(d1_trials):
        L = int(rng.integers(8, 48))
        n_q = int(rng.integers(4, 16))
        d = int(rng.integers(4, 16))
        Q = rng.normal(0.0, 1.0, size=(n_q, d))
        K = rng.normal(0.0, 1.0, size=(L, d))
        V = rng.normal(0.0, 1.0, size=(L, d))
        M = float(np.max(np.linalg.norm(V, axis=1)))
        # Random key and value quantization perturbations (with admissibility projection on V_hat!)
        K_hat = K + rng.normal(0.0, float(rng.uniform(0.01, 0.3)), size=K.shape)
        V_hat = project_admissible_values(V + rng.normal(0.0, float(rng.uniform(0.01, 0.3)), size=V.shape), M)
        cert = compute_cast_quant_certificate(Q, K, V, K_hat, V_hat, scaling=1.0 / math.sqrt(d), M=M)
        if not cert["cert_valid"]:
            d1_violations += 1
        max_ratio = max(max_ratio, cert["tau_actual_exact"] / max(cert["tau_cert_upper"], 1e-12))
    assert d1_violations == 0

    # 2. Theorem D1 exact sharpness witness: L=1, K=K_hat=0, V_hat=-M e_1, V=(-M+nu) e_1 => tau == log(1 + nu/M)!
    M_s = 2.0
    nu_s = 0.9
    Q_s = np.array([[1.0, 0.0]])
    K_s = np.array([[0.0, 0.0]])
    V_s = np.array([[-M_s + nu_s, 0.0]])
    Vh_s = np.array([[-M_s, 0.0]])
    cert_sharp = compute_cast_quant_certificate(Q_s, K_s, V_s, K_s, Vh_s, scaling=1.0, M=M_s)
    expected_sharp = math.log1p(nu_s / M_s)
    assert abs(cert_sharp["tau_actual_exact"] - expected_sharp) < 1e-12
    assert abs(cert_sharp["tau_cert_upper"] - expected_sharp) < 1e-12

    # 3. Theorem D2 block-shared residual correction c_B certificate check on biased residuals
    L_b, d_b = 64, 16
    Q_b = rng.normal(0.0, 1.0, size=(24, d_b))
    K_b = rng.normal(0.0, 1.0, size=(L_b, d_b))
    V_b = rng.normal(0.0, 0.5, size=(L_b, d_b))
    bias = rng.normal(0.0, 0.35, size=(1, d_b))
    Kh_b = K_b - bias + rng.normal(0.0, 0.03, size=K_b.shape)
    c_uncorr = compute_cast_quant_certificate(Q_b, K_b, V_b, Kh_b, V_b, scaling=1.0 / math.sqrt(d_b))
    _, c_tok, _ = fit_block_shared_residual_cB(K_b, Kh_b, Q_b, 1.0 / math.sqrt(d_b), block_size=64, mode="mean_residual")
    c_corr = compute_cast_quant_certificate(Q_b, K_b, V_b, Kh_b, V_b, scaling=1.0 / math.sqrt(d_b), c_block_per_token=c_tok)
    assert c_corr["cert_valid"]
    assert c_corr["tau_cert_upper"] < 0.35 * c_uncorr["tau_cert_upper"]

    # 4. Lossless bit-packing round-trip check for bits in {2, 3, 4, 8} across both axes
    pack_checks = 0
    for bits in (2, 3, 4, 8):
        for axis in (0, 1):
            X = rng.normal(0.0, 1.0, size=(73, 64)).astype(np.float32)
            pkt = pack_quantized_matrix(X, bits=bits, axis=axis, group_size=32)
            X_rec = unpack_quantized_matrix(pkt)
            assert X_rec.shape == X.shape and np.all(np.isfinite(X_rec))
            # Verify repacking the dequantized tensor is idempotent within fp16 rounding!
            pkt2 = pack_quantized_matrix(X_rec, bits=bits, axis=axis, group_size=32)
            X_rec2 = unpack_quantized_matrix(pkt2)
            assert float(np.max(np.abs(X_rec - X_rec2))) < 5e-2
            pack_checks += 1

    # 5. Pass 3 (P1) Theorem D3a: Contribution-weighted positive-lift certificate + closed-form sphere sup + Prop D3b sandwich
    d3a_trials = 300
    d3a_dec_viol = 0
    d3a_ex_viol = 0
    d3b_sandwich_viol = 0
    max_sphere_err = 0.0
    max_tightening = 1.0
    for _ in range(d3a_trials):
        L_q = int(rng.integers(8, 32))
        d_q = int(rng.integers(4, 10))
        Q_t = rng.normal(0.0, 1.0, size=(8, d_q))
        K_t = rng.normal(0.0, 1.0, size=(L_q, d_q))
        V_t = rng.normal(0.0, 0.8, size=(L_q, d_q))
        M_t = float(np.max(np.linalg.norm(V_t, axis=1))) + 0.2
        noise_scale = rng.choice([0.02, 0.05, 0.6], size=(L_q, 1), p=[0.6, 0.25, 0.15])
        Kh_t = K_t + rng.normal(0.0, 1.0, size=K_t.shape) * noise_scale
        Vh_t = project_admissible_values(V_t + rng.normal(0.0, 1.0, size=V_t.shape) * noise_scale, M_t)
        prot_idx = rng.choice(L_q, size=max(1, L_q // 5), replace=False)
        cw = compute_contribution_weighted_certificate(
            Q_t, K_t, V_t, Kh_t, Vh_t, scaling=1.0 / math.sqrt(d_q), M=M_t, protected_idx=prot_idx
        )
        if not cw["d3a_decoded_valid"]:
            d3a_dec_viol += 1
        if not cw["d3a_exact_valid"]:
            d3a_ex_viol += 1
        if not cw["prop_d3b_frozen_sandwich"]["sandwich_valid"]:
            d3b_sandwich_viol += 1
        max_tightening = max(max_tightening, cw["tightening_ratio_d1_over_d3a_dec"])

    # Independent brute-force sphere sampling check for closed-form lambda_star(q)
    d_sp = 6
    U_sp = rng.normal(0.0, 1.0, size=(4000, d_sp))
    U_sp /= np.linalg.norm(U_sp, axis=1, keepdims=True)
    for _ in range(30):
        L_sp = 16
        V_sp = rng.normal(0.0, 0.7, size=(L_sp, d_sp))
        M_sp = float(np.max(np.linalg.norm(V_sp, axis=1))) + 0.1
        logits = rng.normal(0.0, 1.5, size=(4, L_sp))
        P_sp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        P_sp /= np.sum(P_sp, axis=1, keepdims=True)
        expm1_sp = np.expm1(rng.uniform(0.0, 1.2, size=(4, L_sp)))
        lam_cf, ub_t, ub_3 = _exact_closed_form_sphere_sup(P_sp, V_sp, expm1_sp, M_sp)
        for qi in range(4):
            a_u = 1.0 + (U_sp @ V_sp.T) / (2.0 * M_sp)
            num = (a_u * (P_sp[qi][None, :] * expm1_sp[qi][None, :])).sum(axis=1)
            den = (a_u * P_sp[qi][None, :]).sum(axis=1)
            mc_sup = float(np.max(num / den))
            assert lam_cf[qi] + 1e-10 >= mc_sup
            max_sphere_err = max(max_sphere_err, float(lam_cf[qi] - mc_sup))
            assert ub_t[qi] + 1e-10 >= lam_cf[qi]
            assert ub_3[qi] + 1e-10 >= ub_t[qi]

    assert d3a_dec_viol == 0 and d3a_ex_viol == 0 and d3b_sandwich_viol == 0

    # 6. Publication Pass 1 Audit of Theorem 2(d) Stronger Pointwise-Min Certificate,
    #    Max-Weight Strict Suboptimality, Pre-Compression Modularity, and Empirical vs Minimax Separation
    pmin_trials = 200
    pmin_viol = 0
    strictly_better_than_max_count = 0
    max_ratio_max_over_pmin = 1.0
    max_exact_modularity_drift = 0.0
    U_chk = rng.normal(0.0, 1.0, size=(128, 6))
    U_chk /= np.linalg.norm(U_chk, axis=1, keepdims=True)
    for _ in range(pmin_trials):
        L_m, d_m = 12, 6
        Q_m = rng.normal(0.0, 1.0, size=(4, d_m))
        K_m = rng.normal(0.0, 1.0, size=(L_m, d_m))
        V_m = rng.normal(0.0, 0.7, size=(L_m, d_m))
        M_m = float(np.max(np.linalg.norm(V_m, axis=1))) + 0.15
        Kh_m = K_m + rng.normal(0.0, 0.25, size=K_m.shape)
        Vh_m = project_admissible_values(V_m + rng.normal(0.0, 0.25, size=V_m.shape), M_m)
        sc_m = 1.0 / math.sqrt(d_m)

        St = (Q_m @ K_m.T) * sc_m
        Sh = (Q_m @ Kh_m.T) * sc_m
        t_m = np.abs(St - Sh) + np.log1p(np.linalg.norm(V_m - Vh_m, axis=1) / M_m)[None, :]
        et_m = np.exp(t_m)
        expm1_m = np.expm1(t_m)

        for qi in range(4):
            a_t = 1.0 + (U_chk @ V_m.T) / (2.0 * M_m)     # [nU, L]
            a_h = 1.0 + (U_chk @ Vh_m.T) / (2.0 * M_m)
            # Shift scores by common max for numerical stability
            sh = max(float(St[qi].max()), float(Sh[qi].max()))
            Pt_u = np.exp(St[qi] - sh)[None, :] * a_t
            Ph_u = np.exp(Sh[qi] - sh)[None, :] * a_h
            P_tot = Pt_u.sum(axis=1)
            Ph_tot = Ph_u.sum(axis=1)
            pi_t = Pt_u / P_tot[:, None]
            pi_h = Ph_u / Ph_tot[:, None]

            actual_abs = np.abs(np.log(P_tot / Ph_tot))
            b_true = np.log(np.sum(pi_t * et_m[qi][None, :], axis=1))
            b_dec = np.log(np.sum(pi_h * et_m[qi][None, :], axis=1))
            b_pmin = np.minimum(b_true, b_dec)
            b_maxw = np.log1p(np.sum(np.maximum(pi_t, pi_h) * expm1_m[qi][None, :], axis=1))

            if np.any(actual_abs > b_pmin + 1e-10) or np.any(b_pmin > b_maxw + 1e-10):
                pmin_viol += 1
            if float(np.max(b_pmin)) < float(np.max(b_maxw)) - 1e-12:
                strictly_better_than_max_count += 1
                max_ratio_max_over_pmin = max(max_ratio_max_over_pmin, float(np.max(b_maxw)) / max(float(np.max(b_pmin)), 1e-12))

            # Exact-weight pre-compression modularity: restoring U sets t_j=0 on U without changing pi_t!
            U_set = np.array([0, 3, 7])
            not_U = np.setdiff1d(np.arange(L_m), U_set)
            t_after = t_m[qi].copy()
            t_after[U_set] = 0.0
            rhs_after = np.sum(pi_t * np.expm1(t_after)[None, :], axis=1)
            rhs_diff = np.sum(pi_t * expm1_m[qi][None, :], axis=1) - np.sum(pi_t[:, U_set] * expm1_m[qi, U_set][None, :], axis=1)
            max_exact_modularity_drift = max(max_exact_modularity_drift, float(np.max(np.abs(rhs_after - rhs_diff))))

    assert pmin_viol == 0 and max_exact_modularity_drift < 1e-12

    # Explicit witness where max-weight bound EXCEEDS global Theorem D1 (uniform t_j = t > 0, pi != pi_hat)!
    t_const = 0.5
    # Realize both distributions with a common query 1, zero values, unit
    # weights and opposite key pairs. Arbitrary shares can violate the t bound.
    keys = np.array([t_const / 2, -t_const / 2])
    pi_w1 = np.exp(keys) / np.exp(keys).sum()
    pi_w2 = np.exp(-keys) / np.exp(-keys).sum()
    tv_w = 0.5 * float(np.sum(np.abs(pi_w1 - pi_w2)))
    assert abs(tv_w - math.tanh(t_const / 2)) < 1e-12
    b_true_w = math.log(float(np.sum(pi_w1 * math.exp(t_const))))
    b_dec_w = math.log(float(np.sum(pi_w2 * math.exp(t_const))))
    b_max_w = math.log1p(float(np.sum(np.maximum(pi_w1, pi_w2) * math.expm1(t_const))))
    assert abs(b_true_w - t_const) < 1e-12 and abs(b_dec_w - t_const) < 1e-12
    assert abs(b_max_w - math.log1p((1.0 + tv_w) * math.expm1(t_const))) < 1e-12
    assert b_max_w > t_const
    # Equal suprema despite strict improvement on the second query.
    logits = np.array([[1., 1.], [.1, -.1]])
    shares = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    larger = np.log1p((np.maximum(.5, shares) * np.expm1(np.abs(logits))).sum(axis=1))
    smaller = np.abs(logits[:, 0])
    assert smaller[1] < larger[1] and np.isclose(smaller.max(), larger.max())

    # Explicit separation between additive empirical-mean protection and minimax worst-case protection (budget |U|=1):
    # Queries q1, q2; 3 atoms with c_{q,j} = pi_j^{ub}(q)*(e^{t_j(q)}-1):
    #   Atom 0: (0.6, 0.6) -> mean 0.60, leaving residual max = max(0.8, 0.2) = 0.8 if protected
    #   Atom 1: (0.8, 0.0) -> mean 0.40, leaving residual max = max(0.6, 0.8) = 0.8 if protected
    #   Atom 2: (0.0, 0.2) -> mean 0.10
    # Better witness: Atom 0=(0.45, 0.45) [mean 0.45], Atom 1=(0.80, 0.00) [mean 0.40], Atom 2=(0.00, 0.10) [mean 0.05]
    #   Total per query: q1=1.25, q2=0.55.
    #   Mean-greedy picks Atom 0 (mean 0.45): remaining = (0.80, 0.10) -> max = 0.80, mean = 0.45.
    #   Minimax-optimal picks Atom 1 (mean 0.40): remaining = (0.45, 0.55) -> max = 0.55 < 0.80 (while mean = 0.50 > 0.45)!
    C_sep = np.array([[0.45, 0.80, 0.00], [0.45, 0.00, 0.10]])
    mean_scores = C_sep.mean(axis=0)
    pick_mean = int(np.argmax(mean_scores))  # Atom 0
    rem_mean_pick = C_sep.sum(axis=1) - C_sep[:, pick_mean]
    rem_minimax_pick = C_sep.sum(axis=1) - C_sep[:, 1]
    assert pick_mean == 0 and float(rem_minimax_pick.max()) < float(rem_mean_pick.max()) - 0.2

    # Publication Pass 2: Pointwise-min domain-supremum non-strictness counterexample!
    # Domain Q = {q1, q2}: at q1, pi != pi_hat so pmin < max-weight strictly; at q2, pi == pi_hat with larger t,
    # so sup_{q} pmin == sup_{q} max-weight identically!
    t_q1 = np.array([0.2, 0.2]); pi1 = np.array([0.8, 0.2]); pih1 = np.array([0.2, 0.8])
    t_q2 = np.array([1.0, 1.0]); pi2 = np.array([0.5, 0.5]); pih2 = np.array([0.5, 0.5])
    pmin_q1 = min(math.log(float(np.sum(pi1 * np.exp(t_q1)))), math.log(float(np.sum(pih1 * np.exp(t_q1)))))
    maxw_q1 = math.log1p(float(np.sum(np.maximum(pi1, pih1) * np.expm1(t_q1))))
    pmin_q2 = min(math.log(float(np.sum(pi2 * np.exp(t_q2)))), math.log(float(np.sum(pih2 * np.exp(t_q2)))))
    maxw_q2 = math.log1p(float(np.sum(np.maximum(pi2, pih2) * np.expm1(t_q2))))
    assert pmin_q1 < maxw_q1 - 0.05 and abs(max(pmin_q1, pmin_q2) - max(maxw_q1, maxw_q2)) < 1e-12

    return {
        "d1_cert_trials": d1_trials,
        "d1_cert_violations": d1_violations,
        "d1_max_actual_to_cert_ratio": round(max_ratio, 5),
        "d1_exact_sharpness_witness": {"expected": round(expected_sharp, 6), "actual": round(cert_sharp["tau_actual_exact"], 6)},
        "d2_biased_residual_cert_reduction": {
            "uncorrected_tau_cert": round(c_uncorr["tau_cert_upper"], 4),
            "cB_corrected_tau_cert": round(c_corr["tau_cert_upper"], 4),
        },
        "d3a_contrib_weighted_trials": d3a_trials,
        "d3a_decoded_violations": d3a_dec_viol,
        "d3a_exact_weight_violations": d3a_ex_viol,
        "d3a_max_tightening_over_d1": round(max_tightening, 2),
        "d3a_closed_form_vs_sphere_mc_max_gap": round(max_sphere_err, 5),
        "d3b_frozen_sandwich_violations": d3b_sandwich_viol,
        "pub1_pointwise_min_cert_trials": pmin_trials * 4,
        "pub1_pointwise_min_violations": pmin_viol,
        "pub1_strictly_better_than_maxweight_count": strictly_better_than_max_count,
        "pub1_maxweight_over_pmin_max_ratio": round(max_ratio_max_over_pmin, 3),
        "pub1_maxweight_exceeds_d1_witness": {"t_const": t_const, "b_true_and_dec": round(b_true_w, 6), "b_maxweight": round(b_max_w, 6)},
        "pub1_exact_weight_modularity_max_drift": float(max_exact_modularity_drift),
        "pub1_mean_vs_minimax_protection_witness": {
            "mean_greedy_worst_q": round(float(rem_mean_pick.max()), 4),
            "minimax_opt_worst_q": round(float(rem_minimax_pick.max()), 4),
        },
        "pub2_supremum_nonstrictness_witness": {
            "q1_pmin": round(pmin_q1, 6),
            "q1_maxw": round(maxw_q1, 6),
            "sup_pmin": round(max(pmin_q1, pmin_q2), 6),
            "sup_maxw": round(max(maxw_q1, maxw_q2), 6),
        },
        "bit_pack_roundtrip_checks": pack_checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CAST Paper III theory (Theorems 1, 2 & 3 primitives).")
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    res_a = verify_workstream_a(rng)
    res_b = verify_workstream_b(rng)
    res_c = verify_workstream_c(rng)
    res_d = verify_workstream_d_quant(rng)
    summary = {
        "seed": args.seed,
        "workstream_a": res_a,
        "workstream_b": res_b,
        "workstream_c": res_c,
        "workstream_d_quant": res_d,
        "status": "ALL_PASSED",
    }

    print(f"CAST Paper III theory verification (seed {args.seed}): ALL PASSED")
    print(f"  Theorem 1 (Selectivity): {res_a['random_matrix_trials']} rank trials "
          f"({res_a['strict_dd_trials']} strict-DD), "
          f"{res_a['tight_block_cases']} tight block cases, "
          f"{res_a['spread_refinement_checks']} spread checks, "
          f"{res_a['l1_signed_rank_checks']} l1-rank checks, "
          f"bounded alpha=(1+gamma)/2 sharpness verified across 4 gammas & r=4 finite-rho max_p={res_a['a2_boundary_alpha_half_sharpness']['bounded_r4_k2_alpha_045']['max_p_strictly_lt_half']}")
    print(f"    A3 low-coherence: d={res_a['a3_low_coherence']['d']}, m={res_a['a3_low_coherence']['m']}, "
          f"mu={res_a['a3_low_coherence']['mu_emp']}, rho={res_a['a3_low_coherence']['rho']}, "
          f"R_0.25={res_a['a3_low_coherence']['R_alpha']}")
    print(f"    A3 counterexample: L={res_a['a3_high_selectivity_rank2_counterexample']['L']}, "
          f"single-query sel={res_a['a3_high_selectivity_rank2_counterexample']['single_query_selectivity']}, "
          f"exact rank={res_a['a3_high_selectivity_rank2_counterexample']['exact_kernel_rank']}")
    print(f"  Theorem 2a (Merge & Safe Calibrate): {res_b['b1_merge_trials']} merge trials "
          f"(up to {res_b['b1_max_gain_over_maxlaw_factor']}x tighter), "
          f"{res_c['c1_thompson_closed_form_trials']} Thompson trials (err={res_c['c1_max_err_vs_ball_sampling']:.2e}), "
          f"{res_c['c2_dH_direct_trials']} d_H quasiconvex trials ({res_c['c2_flat_plateau_cases_solved']} plateaus, viol=0), "
          f"{res_c['c3_safe_monotonicity_trials']} Safe-Calibrate trials (viol={res_c['c3_pointwise_violations']}, "
          f"fixed-suf counterex {res_c['c3_fixed_suffix_counterexample']['err_c1']}->{res_c['c3_fixed_suffix_counterexample']['err_c2_exact_mass']})")
    print(f"  Theorem 2b (CAST-Quant): {res_d['d1_cert_trials']} D1 trials "
          f"(viol={res_d['d1_cert_violations']}, exact sharpness {res_d['d1_exact_sharpness_witness']['actual']}=={res_d['d1_exact_sharpness_witness']['expected']}), "
          f"{res_d['d3a_contrib_weighted_trials']} D3a contrib-weighted trials (dec_viol={res_d['d3a_decoded_violations']}, "
          f"ex_viol={res_d['d3a_exact_weight_violations']}, sandwich_viol={res_d['d3b_frozen_sandwich_violations']}, "
          f"up to {res_d['d3a_max_tightening_over_d1']}x tighter than D1), "
          f"{res_d['bit_pack_roundtrip_checks']} bit-pack checks")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
