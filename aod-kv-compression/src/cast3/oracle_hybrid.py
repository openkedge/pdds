"""Workstream D: Oracle Feasibility & Baseline Comparison Harness.

Compares 11 KV-cache / attention-memory representations under identical calibration
information, GQA shared KV-head constraints, context splits, and encoded-byte budgets:
  1. full_kv                          - Exact full KV cache (reference)
  2. random_retention                 - Uniform random unweighted retention
  3. attn_eviction                    - Historical-attention eviction (sinks + top-hist, unweighted)
  4. uniform_reweighted_eviction      - Uniform random retention with exact mass weight L/m
  5. attention_matching               - Zweiger et al. (ICML 2026): RMS keys + NNLS beta + OLS C_v
  6. balancekv                        - Kochetkova et al. (NeurIPS 2025): SoftmaxBalance + dyadic 2^l
  7. haverbeck_protected_clustering   - Haverbeck et al. (NeurIPS 2026): ClusterReduce heavy+sliced
  8. pure_recurrent_favor_plus        - Performer FAVOR+ positive random features (exact byte match)
  9. oracle_exact_bg_partition        - [ORACLE] Retrospective exact top-future + unweighted eviction
 10. oracle_hybrid_calibrated         - [ORACLE] Retrospective exact + positive weighted clustered bg
                                        with projective mass calibration (S_E + S_C)
 11. online_historical_hybrid         - Causal historical/envelope admission (S_E) + positive weighted
                                        clustered/mass-matched episodic background (S_C)

Evaluates on held-out future queries (strictly after T_cut):
  - Current normalized attention output error ||F - F_hat||_2
  - Log-partition error |log(D_hat / D)|
  - Exact relaxed append-observational error d_app(S, S_hat; q)
  - Realized common-suffix continuation error ||F(S + X_suf) - F(S_hat + X_suf)||_2
  - Worst-head fidelity across all GQA query heads sharing the KV head
  - Exact encoded storage in bytes and compression/query runtime.
"""

from __future__ import annotations

import math
import time
from typing import Any
import numpy as np
from scipy.optimize import lsq_linear, minimize, nnls
from sklearn.cluster import MiniBatchKMeans
import torch

from .calibrate import build_suffix_mass_grid, calibrate_minimax_dH_direct, eval_dH_pointwise_on_grid
from .memory_atlas import exact_append_distance_batch
from .trace_capture import LayerTrace, chunked_causal_attention_and_lse


# =============================================================================
# Core Atomic / Feature State Evaluators
# =============================================================================

def eval_weighted_atomic_state(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    log_weights: np.ndarray,
    scaling: float,
    *,
    use_gpu: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate normalized output F [nQ, d_v] and log-partition lse [nQ] for positive weighted atoms.

    Automatically offloads large evaluations (nQ * m >= 262,144) to CUDA in chunked float32
    with exact online logsumexp accumulation (bounded VRAM even at 128K context).
    """
    nQ = Q.shape[0]
    m = K.shape[0]
    if m == 0:
        return np.zeros((nQ, V.shape[1]), dtype=np.float64), np.full(nQ, -np.inf, dtype=np.float64)

    run_cuda = (
        torch.cuda.is_available() and (nQ * m >= 262_144)
        if use_gpu is None
        else (use_gpu and torch.cuda.is_available())
    )
    if run_cuda:
        device = torch.device("cuda")
        d_v = V.shape[1]
        q_chunk = 2048
        k_chunk = 8192
        with torch.no_grad():
            Qt = torch.from_numpy(np.ascontiguousarray(Q, dtype=np.float32)).to(device)
            Kt = torch.from_numpy(np.ascontiguousarray(K, dtype=np.float32)).to(device)
            Vt = torch.from_numpy(np.ascontiguousarray(V, dtype=np.float32)).to(device)
            lwt = torch.from_numpy(np.ascontiguousarray(log_weights, dtype=np.float32)).to(device)

            F_out = torch.empty((nQ, d_v), dtype=torch.float32, device=device)
            lse_out = torch.empty((nQ,), dtype=torch.float64, device=device)

            for q0 in range(0, nQ, q_chunk):
                q1 = min(nQ, q0 + q_chunk)
                qc = Qt[q0:q1]
                if m <= k_chunk:
                    sc = torch.matmul(qc, Kt.T) * scaling + lwt.unsqueeze(0)
                    rm_c = sc.max(dim=1, keepdim=True).values
                    w_c = torch.exp(sc - rm_c)
                    ds_c = w_c.sum(dim=1)
                    lse_out[q0:q1] = rm_c[:, 0].to(torch.float64) + torch.log(
                        ds_c.to(torch.float64).clamp_min(1e-300)
                    )
                    F_out[q0:q1] = torch.matmul(w_c, Vt) / ds_c.clamp_min(1e-30).unsqueeze(1)
                else:
                    bq = q1 - q0
                    m_run = torch.full((bq,), -float("inf"), dtype=torch.float32, device=device)
                    l_run = torch.zeros((bq,), dtype=torch.float32, device=device)
                    acc = torch.zeros((bq, d_v), dtype=torch.float32, device=device)
                    for k0 in range(0, m, k_chunk):
                        k1 = min(m, k0 + k_chunk)
                        sc = torch.matmul(qc, Kt[k0:k1].T) * scaling + lwt[k0:k1].unsqueeze(0)
                        bm = sc.max(dim=1).values
                        nm = torch.maximum(m_run, bm)
                        alpha_old = torch.where(
                            torch.isfinite(m_run), torch.exp(m_run - nm), torch.zeros_like(m_run)
                        )
                        w_c = torch.exp(sc - nm.unsqueeze(1))
                        l_run = l_run * alpha_old + w_c.sum(dim=1)
                        acc = acc * alpha_old.unsqueeze(1) + torch.matmul(w_c, Vt[k0:k1])
                        m_run = nm
                    lse_out[q0:q1] = m_run.to(torch.float64) + torch.log(
                        l_run.to(torch.float64).clamp_min(1e-300)
                    )
                    F_out[q0:q1] = acc / l_run.clamp_min(1e-30).unsqueeze(1)

            F_np = F_out.cpu().numpy().astype(np.float64)
            lse_np = lse_out.cpu().numpy()
            del Qt, Kt, Vt, lwt, F_out, lse_out
        return F_np, lse_np

    scores = (Q @ K.T) * scaling + log_weights[None, :]  # [nQ, m]
    row_max = np.max(scores, axis=1, keepdims=True)
    W = np.exp(scores - row_max)
    D_s = np.sum(W, axis=1)
    lse = row_max[:, 0] + np.log(np.maximum(D_s, 1e-300))
    F = (W @ V) / np.maximum(D_s[:, None], 1e-300)
    return F, lse


def _max_softmax_weight_per_key(
    Q: np.ndarray,
    K: np.ndarray,
    scaling: float,
) -> np.ndarray:
    """Compute max_q softmax(scaling * q^T K)_j without materializing full [nQ, m] matrix."""
    nQ, m = Q.shape[0], K.shape[0]
    if nQ == 0 or m == 0:
        return np.zeros(m, dtype=np.float64)
    if torch.cuda.is_available() and (nQ * m >= 262_144):
        device = torch.device("cuda")
        q_chunk = 2048
        k_chunk = 8192
        with torch.no_grad():
            Qt = torch.from_numpy(np.ascontiguousarray(Q, dtype=np.float32)).to(device)
            Kt = torch.from_numpy(np.ascontiguousarray(K, dtype=np.float32)).to(device)
            max_p = torch.zeros((m,), dtype=torch.float32, device=device)
            for q0 in range(0, nQ, q_chunk):
                q1 = min(nQ, q0 + q_chunk)
                qc = Qt[q0:q1]
                if m <= k_chunk:
                    sc = torch.matmul(qc, Kt.T) * scaling
                    sc = sc - sc.max(dim=1, keepdim=True).values
                    w = torch.exp(sc)
                    p = w / w.sum(dim=1, keepdim=True).clamp_min(1e-30)
                    max_p = torch.maximum(max_p, p.max(dim=0).values)
                else:
                    bq = q1 - q0
                    m_run = torch.full((bq,), -float("inf"), dtype=torch.float32, device=device)
                    l_run = torch.zeros((bq,), dtype=torch.float32, device=device)
                    for k0 in range(0, m, k_chunk):
                        k1 = min(m, k0 + k_chunk)
                        sc = torch.matmul(qc, Kt[k0:k1].T) * scaling
                        bm = sc.max(dim=1).values
                        nm = torch.maximum(m_run, bm)
                        l_run = l_run * torch.where(
                            torch.isfinite(m_run), torch.exp(m_run - nm), torch.zeros_like(m_run)
                        ) + torch.exp(sc - nm.unsqueeze(1)).sum(dim=1)
                        m_run = nm
                    lse = m_run + torch.log(l_run.clamp_min(1e-30))
                    for k0 in range(0, m, k_chunk):
                        k1 = min(m, k0 + k_chunk)
                        sc = torch.matmul(qc, Kt[k0:k1].T) * scaling
                        p = torch.exp(sc - lse.unsqueeze(1))
                        max_p[k0:k1] = torch.maximum(max_p[k0:k1], p.max(dim=0).values)
            out = max_p.cpu().numpy().astype(np.float64)
            del Qt, Kt, max_p
        return out

    max_p_cpu = np.zeros(m, dtype=np.float64)
    for q0 in range(0, nQ, 1024):
        q1 = min(nQ, q0 + 1024)
        s = (Q[q0:q1] @ K.T) * scaling
        s -= np.max(s, axis=1, keepdims=True)
        a = np.exp(s)
        a /= np.maximum(np.sum(a, axis=1, keepdims=True), 1e-300)
        max_p_cpu = np.maximum(max_p_cpu, np.max(a, axis=0))
    return max_p_cpu


def combine_prefix_and_suffix(
    F_pre: np.ndarray,
    lse_pre: np.ndarray,
    F_suf: np.ndarray,
    lse_suf: np.ndarray,
) -> np.ndarray:
    """Exact FlashAttention/CAST state merge of prefix (F_pre, lse_pre) and common suffix (F_suf, lse_suf)."""
    m = np.maximum(lse_pre, lse_suf)
    w_pre = np.where(np.isfinite(lse_pre), np.exp(lse_pre - m), 0.0)
    w_suf = np.where(np.isfinite(lse_suf), np.exp(lse_suf - m), 0.0)
    denom = np.maximum(w_pre + w_suf, 1e-300)
    return (w_pre[:, None] * F_pre + w_suf[:, None] * F_suf) / denom[:, None]


# =============================================================================
# Faithful Baseline Implementations
# =============================================================================

def _solve_nnls_safe(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Numerically robust nonnegative least squares min_{w >= 0} ||A w - b||_2.

    SciPy >= 1.12's active-set ``nnls`` forms normal equations A^T A and can cycle
    (raising RuntimeError) or hit singular submatrices (LinAlgError) when A is
    underdetermined (m < n, e.g., long-context Attention Matching) or ill-conditioned.
    Uses a staged fallback:
      1. Standard ``nnls`` (for n <= 2048) with bounded maxiter;
      2. Relaxed-tolerance ``nnls`` to suppress A^T A roundoff cycling;
      3. QR-based ``lsq_linear(..., method='bvls')`` (avoids forming A^T A);
      4. O(m*n) bound-constrained L-BFGS-B (handles arbitrary n safely).
    """
    m, n = A.shape
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if m == 0:
        return np.ones(n, dtype=np.float64)

    if n <= 2048:
        maxiter_fast = max(4 * min(m, n), 500)
        try:
            w, _ = nnls(A, b, maxiter=maxiter_fast)
            if np.all(np.isfinite(w)):
                return w
        except (RuntimeError, np.linalg.LinAlgError):
            pass

        a_norm = float(np.linalg.norm(A, ord=1))
        atol_rel = max(1e-8, max(m, n) * max(a_norm, 1.0) * 1e-13)
        try:
            w, _ = nnls(A, b, maxiter=max(6 * min(m, n), 1000), atol=atol_rel)
            if np.all(np.isfinite(w)):
                return w
        except (TypeError, RuntimeError, np.linalg.LinAlgError):
            pass

    if n <= 4096:
        try:
            res = lsq_linear(
                A,
                b,
                bounds=(0.0, np.inf),
                method="bvls",
                max_iter=max(4 * min(m, n), 500),
            )
            if np.all(np.isfinite(res.x)):
                return np.maximum(res.x, 0.0)
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            pass

    a_sum = float(np.sum(A))
    w_init_scale = max(1.0, float(np.sum(b)) / a_sum) if a_sum > 1e-12 else 1.0
    w0 = np.full(n, w_init_scale, dtype=np.float64)

    def _obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        r = A @ w - b
        return 0.5 * float(np.dot(r, r)), A.T @ r

    res_opt = minimize(
        _obj_and_grad,
        w0,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * n,
        options={"maxiter": 300, "ftol": 1e-12, "gtol": 1e-8},
    )
    w_out = np.maximum(np.asarray(res_opt.x, dtype=np.float64), 0.0)
    if not np.all(np.isfinite(w_out)):
        return np.zeros(n, dtype=np.float64)
    return w_out


def _fit_attention_matching(
    K_hist: np.ndarray,
    V_hist: np.ndarray,
    Q_ref: np.ndarray,
    m_slots: int,
    scaling: float,
    ridge: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zweiger et al. (ICML 2026) Attention Matching (AM-HighestAttnKeys):
      1. Select m_slots original keys by RMS attention weight over Q_ref.
      2. Fit w_j = exp(beta_j) >= 0 via NNLS matching attention mass on Q_ref.
      3. Fit C_v via ridge-regularized OLS matching attention outputs on Q_ref.
    """
    L, d_k = K_hist.shape
    d_v = V_hist.shape[1]
    m_slots = max(1, min(L, m_slots))

    # Exact reference attention weights, masses (gauge-stabilized per query!), and outputs on Q_ref
    S_ref = (Q_ref @ K_hist.T) * scaling  # [n_ref, L]
    row_max = np.max(S_ref, axis=1, keepdims=True)
    W_ref = np.exp(S_ref - row_max)
    m_vec = np.sum(W_ref, axis=1)                       # scaled exact mass sum_j exp(s_ij - row_max_i)
    A_prob = W_ref / np.maximum(m_vec[:, None], 1e-300)
    Y_ref = A_prob @ V_hist                             # [n_ref, d_v]

    # Step 1: Highest RMS attention keys (Zweiger et al. Sec. 3.3)
    rms_scores = np.sqrt(np.mean(A_prob * A_prob, axis=0))
    sel = np.sort(np.argpartition(rms_scores, -m_slots)[-m_slots:])
    C_k = K_hist[sel]

    # Step 2: NNLS for w_j = exp(beta_j) on normalized rows (dividing each row by m_vec stabilizes scale!)
    # Exact objective in relative mass scale: || (exp(q_i^T C_k - row_max_i) / m_i) w - 1 ||_2^2
    A_mass = np.exp((Q_ref @ C_k.T) * scaling - row_max) / np.maximum(m_vec[:, None], 1e-300)
    target_ones = np.ones(Q_ref.shape[0], dtype=np.float64)
    w_nnls = _solve_nnls_safe(A_mass, target_ones)
    # Clamp tiny/zero weights as in Zweiger et al. Sec. 3.2 (and preserve positive mass fallback)
    if np.sum(w_nnls) <= 1e-12:
        w_nnls = np.full(m_slots, L / float(m_slots), dtype=np.float64)
    w_clamped = np.maximum(w_nnls, 1e-6)
    beta = np.log(w_clamped)

    # Step 3: Ridge-stabilized OLS for C_v (Zweiger et al. Eq. 3-4)
    S_c = (Q_ref @ C_k.T) * scaling + beta[None, :]
    S_c -= np.max(S_c, axis=1, keepdims=True)
    X_c = np.exp(S_c)
    X_c /= np.maximum(np.sum(X_c, axis=1, keepdims=True), 1e-300)  # [n_ref, m_slots]
    n_ref = X_c.shape[0]
    if m_slots <= n_ref:
        XtX = X_c.T @ X_c + ridge * np.eye(m_slots)
        C_v = np.linalg.solve(XtX, X_c.T @ Y_ref)
    else:
        # Exact Woodbury/dual identity: (X^T X + r I)^-1 X^T Y = X^T (X X^T + r I)^-1 Y
        XXt = X_c @ X_c.T + ridge * np.eye(n_ref)
        C_v = X_c.T @ np.linalg.solve(XXt, Y_ref)

    # Project C_v rows softly if extreme numerical blowup occurs (preserve admissibility bound 2*M)
    M_val = float(np.max(np.linalg.norm(V_hist, axis=1))) + 1e-12
    cv_norms = np.linalg.norm(C_v, axis=1, keepdims=True)
    C_v = np.where(cv_norms > 2.0 * M_val, C_v * (2.0 * M_val / np.maximum(cv_norms, 1e-12)), C_v)
    return C_k, C_v, beta


def _softmax_balance_halve(
    K_blk: np.ndarray,
    V_blk: np.ndarray,
    scaling: float,
    rng: np.random.Generator,
    c_scale: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Single halving step of BalanceKV's SoftmaxBalance (Kochetkova et al., Algorithm 2).

    Uses the stabilized kernel Gram entries exp(scale * <k_i, k_j> - shift) * (1 + <v_i, v_j>/M^2)
    so the self-balancing walk balances both numerator and denominator jointly without float overflow.
    """
    n = K_blk.shape[0]
    if n <= 2:
        return K_blk[:1], V_blk[:1]

    # Stabilized RKHS Gram matrix G_ij = exp(scaling * <k_i, k_j>) * (1 + <v_i, v_j> / M^2)
    # To prevent overflow at realistic transformer key norms, shift exponent by max diagonal
    # (note: shifting all entries by common constant cancels in y^T eta / (c * R^2)!).
    if torch.cuda.is_available() and n >= 512 and n <= 16384:
        device = torch.device("cuda")
        with torch.no_grad():
            Kt = torch.from_numpy(np.ascontiguousarray(K_blk, dtype=np.float32)).to(device)
            Vt = torch.from_numpy(np.ascontiguousarray(V_blk, dtype=np.float32)).to(device)
            G_score = torch.matmul(Kt, Kt.T) * scaling
            max_s = G_score.max()
            G_k = torch.exp(G_score - max_s)
            M2 = (Vt * Vt).sum(dim=1).max().clamp_min(1e-12)
            G_v = 1.0 + torch.matmul(Vt, Vt.T) / M2
            G = (G_k * G_v).cpu().numpy().astype(np.float64)
            del Kt, Vt, G_score, G_k, G_v
    else:
        G_score = (K_blk @ K_blk.T) * scaling
        max_s = float(np.max(G_score))
        G_k = np.exp(G_score - max_s)
        M2 = float(np.max(np.sum(V_blk * V_blk, axis=1))) + 1e-12
        G_v = 1.0 + (V_blk @ V_blk.T) / M2
        G = G_k * G_v  # PSD joint numerator+denominator kernel matrix

    # Adaptive radius R^2 = max_i G_ii (matches Alweiss et al. / SoftmaxBalance self-balancing scale)
    R2 = float(np.max(np.diag(G))) + 1e-12
    c_thresh = c_scale * math.sqrt(max(1.0, math.log(n + 2))) * R2

    eta = np.zeros(n, dtype=np.float64)
    for j in range(n):
        dot = float(G[j, :j] @ eta[:j]) if j > 0 else 0.0
        # Clip probability into [0, 1] rather than aborting (practical stabilization of Alg. 2)
        p_j = float(np.clip(0.5 - dot / (2.0 * c_thresh), 0.0, 1.0))
        eta[j] = 1.0 if rng.random() < p_j else -1.0

    pos_idx = np.where(eta > 0)[0]
    neg_idx = np.where(eta < 0)[0]
    keep = pos_idx if (0 < pos_idx.size <= neg_idx.size or neg_idx.size == 0) else neg_idx
    return K_blk[keep], V_blk[keep]


def _fit_balancekv(
    K_hist: np.ndarray,
    V_hist: np.ndarray,
    m_slots: int,
    scaling: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """BalanceKV (Kochetkova et al., NeurIPS 2025): recursive SoftmaxBalance halving with dyadic weights."""
    L = K_hist.shape[0]
    m_slots = max(1, min(L, m_slots))
    # Preserve initial 2 sinks exactly if budget allows (as in BalanceKV Sec. 4.1 experimental setup)
    n_sinks = min(2, max(0, m_slots - 4))
    K_rem = K_hist[n_sinks:]
    V_rem = V_hist[n_sinks:]
    target_rem = max(1, m_slots - n_sinks)

    # Recursively halve with SoftmaxBalance until size <= target_rem (tracking dyadic weight 2^ell)
    K_cur, V_cur = K_rem, V_rem
    weight = 1.0
    while K_cur.shape[0] > 2 * target_rem and K_cur.shape[0] > 4:
        n_before = K_cur.shape[0]
        K_cur, V_cur = _softmax_balance_halve(K_cur, V_cur, scaling, rng)
        weight *= n_before / max(K_cur.shape[0], 1)

    # Final exact-budget trim if still slightly above target_rem (preserve exact total mass)
    if K_cur.shape[0] > target_rem:
        idx = rng.choice(K_cur.shape[0], size=target_rem, replace=False)
        weight *= K_cur.shape[0] / float(target_rem)
        K_cur = K_cur[idx]
        V_cur = V_cur[idx]

    if n_sinks > 0:
        K_out = np.vstack([K_hist[:n_sinks], K_cur])
        V_out = np.vstack([V_hist[:n_sinks], V_cur])
        w_out = np.concatenate([np.ones(n_sinks), np.full(K_cur.shape[0], weight)])
    else:
        K_out, V_out = K_cur, V_cur
        w_out = np.full(K_cur.shape[0], weight)
    return K_out, V_out, np.log(np.maximum(w_out, 1e-12))


def _fit_haverbeck_protected_clustering(
    K_hist: np.ndarray,
    V_hist: np.ndarray,
    Q_ref: np.ndarray,
    m_slots: int,
    scaling: float,
    rng: np.random.Generator,
    n_proj_dirs: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Haverbeck et al. (NeurIPS 2026) ClusterReduce (Algorithm 6 + Appendix D sliced equal-mass clustering).

    Uses query-aware response profile features Phi(k, v) evaluated on Q_ref (compressed via top SVD
    coordinates), retains heavy-mass atoms exactly, and clusters light atoms via optimal 1D sliced
    equal-mass intervals, sampling one representative per slot with exact total-mass restoration.
    """
    L, d_k = K_hist.shape
    m_slots = max(1, min(L, m_slots))
    if m_slots >= L:
        return K_hist.copy(), V_hist.copy(), np.zeros(L, dtype=np.float64)

    # Compute importance weights / response features from Q_ref
    S_ref = (Q_ref @ K_hist.T) * scaling
    S_ref -= np.max(S_ref, axis=1, keepdims=True)
    A_ref = np.exp(S_ref)
    A_ref /= np.maximum(np.sum(A_ref, axis=1, keepdims=True), 1e-300)  # [n_ref, L]

    # Protected feature representation Phi_i in R^r: concatenate key/value normalized coords + response columns
    # Compute leading eigenspace of response profile matrix [A_ref^T (attention profile) + normalized K, V]
    k_std = K_hist / (np.linalg.norm(K_hist, axis=1, keepdims=True) + 1e-8)
    v_std = V_hist / (np.linalg.norm(V_hist, axis=1, keepdims=True) + 1e-8)
    # Sample up to 32 ref queries for response profile features
    rq_idx = np.linspace(0, A_ref.shape[0] - 1, min(32, A_ref.shape[0]), dtype=int)
    Phi = np.hstack([A_ref[rq_idx].T * math.sqrt(L), k_std, v_std])  # [L, <=32+d_k+d_v]
    Phi -= np.mean(Phi, axis=0, keepdims=True)
    # Keep top-min(32, m_slots) principal directions of Phi
    u_phi, s_phi, _ = np.linalg.svd(Phi, full_matrices=False)
    r_prot = min(32, s_phi.size)
    Phi_red = u_phi[:, :r_prot] * s_phi[:r_prot][None, :]

    # Heavy atom protection (tokens whose mean attention > 1/m_slots, capped at m_slots // 2)
    mean_attn = np.mean(A_ref, axis=0)
    heavy_cand = np.where(mean_attn > 1.0 / m_slots)[0]
    if heavy_cand.size > m_slots // 2:
        heavy_idx = heavy_cand[np.argsort(-mean_attn[heavy_cand])[: m_slots // 2]]
    else:
        heavy_idx = heavy_cand
    heavy_set = set(int(i) for i in heavy_idx)
    light_idx = np.array([i for i in range(L) if i not in heavy_set], dtype=np.int64)
    m_light = m_slots - heavy_idx.size

    if m_light <= 0 or light_idx.size == 0:
        keep = heavy_idx[:m_slots]
        return K_hist[keep], V_hist[keep], np.full(keep.size, math.log(L / float(keep.size)))

    # Sliced equal-mass clustering (Appendix D of Haverbeck et al.):
    # Pick random direction u minimizing within-slot squared error in Phi_red
    Phi_l = Phi_red[light_idx]
    n_l = light_idx.size
    best_err = np.inf
    best_order = None
    slot_size = n_l / float(m_light)
    dirs = rng.normal(0.0, 1.0, size=(n_proj_dirs, r_prot))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
    # Also include first principal axis!
    e0 = np.zeros((1, r_prot))
    e0[0, 0] = 1.0
    dirs = np.vstack([e0, dirs])

    for d_vec in dirs:
        proj = Phi_l @ d_vec
        order = np.argsort(proj)
        # Partition sorted indices into m_light equal-mass contiguous slots
        err = 0.0
        for s_idx in range(m_light):
            a = int(math.floor(s_idx * slot_size))
            b = int(math.floor((s_idx + 1) * slot_size))
            if b <= a:
                b = min(n_l, a + 1)
            pts = Phi_l[order[a:b]]
            mu = np.mean(pts, axis=0)
            err += float(np.sum((pts - mu) ** 2))
        if err < best_err:
            best_err = err
            best_order = order

    # Sample one representative per equal-mass slot (exact total-mass weight = slot count)
    chosen_light = []
    chosen_weights = []
    for s_idx in range(m_light):
        a = int(math.floor(s_idx * slot_size))
        b = int(math.floor((s_idx + 1) * slot_size))
        if b <= a:
            continue
        pick = int(best_order[rng.integers(a, b)])
        chosen_light.append(int(light_idx[pick]))
        chosen_weights.append(float(b - a))

    chosen_light_arr = np.array(chosen_light, dtype=np.int64)
    chosen_w_arr = np.array(chosen_weights, dtype=np.float64)
    # Rescale light weights slightly if rounding dropped anything so total weight == n_l exactly
    if chosen_w_arr.size > 0:
        chosen_w_arr *= n_l / float(np.sum(chosen_w_arr))

    if heavy_idx.size > 0:
        K_out = np.vstack([K_hist[heavy_idx], K_hist[chosen_light_arr]])
        V_out = np.vstack([V_hist[heavy_idx], V_hist[chosen_light_arr]])
        w_out = np.concatenate([np.ones(heavy_idx.size), chosen_w_arr])
    else:
        K_out = K_hist[chosen_light_arr]
        V_out = V_hist[chosen_light_arr]
        w_out = chosen_w_arr
    return K_out, V_out, np.log(np.maximum(w_out, 1e-12))


def _fit_and_eval_favor_plus(
    K_hist: np.ndarray,
    V_hist: np.ndarray,
    Q_eval: np.ndarray,
    n_features: int,
    scaling: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Performer FAVOR+ positive orthogonal random features for exp(q^T k * scaling).

    Uses exact gauge stabilization by centering keys at k_bar and restoring exp(q^T k_bar)
    so exp(q_s^T k_s) = exp(q_s^T k_bar) * E[exp(w^T q_s - ||q_s||^2/2) * exp(w^T r_s - ||r_s||^2/2)]!
    """
    d_k = K_hist.shape[1]
    s_root = math.sqrt(scaling)
    k_bar = np.mean(K_hist, axis=0)
    R_s = (K_hist - k_bar[None, :]) * s_root    # [L, d_k]
    Q_s = Q_eval * s_root                       # [nQ, d_k]

    # Orthogonal random Gaussian projection blocks (ORF, Choromanski et al. 2021)
    blocks = []
    n_blocks = max(1, math.ceil(n_features / d_k))
    for _ in range(n_blocks):
        G = rng.normal(0.0, 1.0, size=(d_k, d_k))
        Q_orth, _ = np.linalg.qr(G)
        chi = np.sqrt(rng.chisquare(df=d_k, size=d_k))
        blocks.append(Q_orth * chi[:, None])
    W_orf = np.vstack(blocks)[:n_features]  # [m_feat, d_k]

    # Log-domain stabilized positive features to prevent overflow
    # phi(x) = exp(x @ W^T - ||x||^2/2) / sqrt(m)
    log_phi_k = (R_s @ W_orf.T) - 0.5 * np.sum(R_s * R_s, axis=1, keepdims=True) - 0.5 * math.log(n_features)
    k_shift = float(np.max(log_phi_k))
    phi_k = np.exp(log_phi_k - k_shift)         # [L, m_feat]

    # Recurrent moment state (O(m_feat * (d_v + 1)) storage!)
    M_num = phi_k.T @ V_hist                    # [m_feat, d_v]
    M_den = np.sum(phi_k, axis=0)               # [m_feat]

    # Query evaluation
    log_phi_q = (Q_s @ W_orf.T) - 0.5 * np.sum(Q_s * Q_s, axis=1, keepdims=True) - 0.5 * math.log(n_features)
    q_shift = np.max(log_phi_q, axis=1, keepdims=True)
    phi_q = np.exp(log_phi_q - q_shift)         # [nQ, m_feat]

    num_shifted = phi_q @ M_num                 # [nQ, d_v]
    den_shifted = np.maximum(phi_q @ M_den, 1e-300)  # [nQ]
    F_hat = num_shifted / den_shifted[:, None]
    # Exact log-partition restoring k_bar gauge + k_shift + q_shift
    lse_hat = (Q_eval @ k_bar) * scaling + k_shift + q_shift[:, 0] + np.log(den_shifted)
    return F_hat, lse_hat


def _build_clustered_hybrid(
    K_hist: np.ndarray,
    V_hist: np.ndarray,
    Q_cal: np.ndarray,
    exact_idx: np.ndarray,
    n_clusters: int,
    scaling: float,
    calibrate_mass: bool,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Construct hybrid S_E (exact protected atoms) + S_C (positive weighted clustered summaries).

    Each background cluster b is represented by its positive weighted centroid atom:
      c_b = mean_{j in C_b} k_j,  v_b = mean_{j in C_b} v_j (or query-weighted centroid),
      weight w_b = |C_b| (exact total atomic mass = |C_b|!),
    optionally followed by minimax scalar projective calibration c^* on Q_cal (or NNLS per-cluster
    positive mass calibration on Q_cal while keeping S_E exact!).
    """
    L = K_hist.shape[0]
    exact_mask = np.zeros(L, dtype=bool)
    exact_mask[exact_idx] = True
    bg_idx = np.where(~exact_mask)[0]

    K_e = K_hist[exact_mask]
    V_e = V_hist[exact_mask]
    log_w_e = np.zeros(K_e.shape[0], dtype=np.float64)

    if bg_idx.size == 0 or n_clusters <= 0:
        return K_e, V_e, log_w_e, {"n_exact": int(K_e.shape[0]), "n_bg_atoms": 0}

    n_cl = min(n_clusters, bg_idx.size)
    K_bg = K_hist[bg_idx]
    V_bg = V_hist[bg_idx]

    if n_cl == 1:
        labels = np.zeros(bg_idx.size, dtype=np.int64)
        centers_k = np.mean(K_bg, axis=0, keepdims=True)
    else:
        km = MiniBatchKMeans(n_clusters=n_cl, random_state=seed, n_init=3, batch_size=256)
        labels = km.fit_predict(K_bg)
        centers_k = km.cluster_centers_

    # Compute cluster-mean keys, cluster-mean values, and exact atomic counts w_b = |C_b|
    # Using mean query mu_q to form static Boltzmann-weighted centroid (exact at q = mu_q!)
    mu_q = np.mean(Q_cal, axis=0)
    C_k_list = []
    C_v_list = []
    w_list = []
    for b in range(n_cl):
        idx_b = np.where(labels == b)[0]
        if idx_b.size == 0:
            continue
        Kb = K_bg[idx_b]
        Vb = V_bg[idx_b]
        # Static weight at mu_q: a_j = exp(mu_q^T (k_j - c_b) * scaling)
        cb = centers_k[b]
        s_mu = ((Kb - cb[None, :]) @ mu_q) * scaling
        s_mu_max = float(np.max(s_mu))
        a_rel = np.exp(s_mu - s_mu_max)
        # Weighted key/value centroid at mu_q: preserves first-order behavior around mu_q!
        a_prob = a_rel / np.sum(a_rel)
        k_rep = a_prob @ Kb
        v_rep = a_prob @ Vb
        # Exact mass at q = mu_q: sum_j exp(mu_q^T k_j) = w_b * exp(mu_q^T k_rep)
        # => log w_b = logsumexp(mu_q^T Kb * scaling) - mu_q^T k_rep * scaling
        s_abs = (Kb @ mu_q) * scaling
        sm = float(np.max(s_abs))
        lse_b = sm + math.log(float(np.sum(np.exp(s_abs - sm))))
        log_wb = lse_b - float((k_rep @ mu_q) * scaling)
        # Clamp log_wb within reasonable positive factor around log(|C_b|) to avoid overfitting mu_q
        base_lw = math.log(float(idx_b.size))
        log_wb = float(np.clip(log_wb, base_lw - 2.0, base_lw + 2.0))

        C_k_list.append(k_rep)
        C_v_list.append(v_rep)
        w_list.append(math.exp(log_wb))

    C_k = np.array(C_k_list, dtype=np.float64)
    C_v = np.array(C_v_list, dtype=np.float64)
    w_c = np.array(w_list, dtype=np.float64)

    if calibrate_mass and C_k.shape[0] > 0 and Q_cal.shape[0] > 0:
        # Calibrate positive cluster weights w_c via NNLS matching background denominator mass on Q_cal
        # (keeping exact tier S_E untouched!) + minimax scalar projective calibration fallback
        S_bg_true = (Q_cal @ K_bg.T) * scaling
        rm = np.max(S_bg_true, axis=1, keepdims=True)
        m_bg_true = np.sum(np.exp(S_bg_true - rm), axis=1)
        A_cl = np.exp((Q_cal @ C_k.T) * scaling - rm) / np.maximum(m_bg_true[:, None], 1e-300)
        w_fit = _solve_nnls_safe(A_cl, np.ones(Q_cal.shape[0], dtype=np.float64))
        # Blend safely or clamp to keep strictly positive and prevent wild extrapolation outside Q_cal
        if np.sum(w_fit) > 1e-9:
            # Minimax scalar check on log mass ratio h = log(D_bg_true / D_bg_hat)
            D_fit = A_cl @ np.maximum(w_fit, 1e-3 * w_c)
            h = np.log(1.0 / np.maximum(D_fit, 1e-12))
            log_c_star = 0.5 * (float(np.max(h)) + float(np.min(h)))
            w_c = np.maximum(w_fit, 1e-3 * w_c) * math.exp(float(np.clip(log_c_star, -2.0, 2.0)))
        else:
            # Pure scalar projective calibration of w_c on Q_cal
            D_cur = A_cl @ w_c
            h = np.log(1.0 / np.maximum(D_cur, 1e-12))
            log_c_star = 0.5 * (float(np.max(h)) + float(np.min(h)))
            w_c = w_c * math.exp(float(np.clip(log_c_star, -2.0, 2.0)))

    K_all = np.vstack([K_e, C_k])
    V_all = np.vstack([V_e, C_v])
    log_w_all = np.concatenate([log_w_e, np.log(np.maximum(w_c, 1e-12))])
    return K_all, V_all, log_w_all, {"n_exact": int(K_e.shape[0]), "n_bg_atoms": int(C_k.shape[0])}


def _quantize_affine_grouped(X: np.ndarray, bits: int, axis: int, group_size: int = 32) -> tuple[np.ndarray, int]:
    """KIVI-style grouped asymmetric affine quantization (bits in {2, 4}).

    axis=0: per-channel quantization along sequence length (keys in KIVI).
    axis=1: per-token quantization along head_dim (values in KIVI).
    Returns (X_dequant, exact_storage_bytes) counting packed codes + fp16 scale & zero-point per group.
    """
    qmax = (1 << bits) - 1
    X_work = X.T if axis == 0 else X  # quantize along last dim in groups of group_size
    n_rows, n_cols = X_work.shape
    out = np.empty_like(X_work, dtype=np.float64)
    n_groups = math.ceil(n_cols / group_size)
    for g in range(n_groups):
        c0 = g * group_size
        c1 = min(n_cols, c0 + group_size)
        blk = X_work[:, c0:c1]
        mn = np.min(blk, axis=1, keepdims=True)
        mx = np.max(blk, axis=1, keepdims=True)
        scale = np.maximum((mx - mn) / qmax, 1e-12)
        q = np.clip(np.round((blk - mn) / scale), 0.0, float(qmax))
        out[:, c0:c1] = mn + q * scale
    X_deq = out.T if axis == 0 else out
    code_bytes = math.ceil(n_rows * n_cols * bits / 8)
    # Each group stores 1 fp16 scale + 1 fp16 zero-point = 4 bytes
    meta_bytes = n_rows * n_groups * 4
    return X_deq, int(code_bytes + meta_bytes)


def _fit_snapkv(
    K_hist: np.ndarray,
    V_hist: np.ndarray,
    Q_obs: np.ndarray,
    m_slots: int,
    scaling: float,
    kernel_size: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SnapKV (Li et al., NeurIPS 2024): recent observation window + 1D pooled attention selection."""
    L = K_hist.shape[0]
    m_slots = max(2, min(L, m_slots))
    obs_len = min(max(4, m_slots // 4), L // 4, 32)
    keep_recent = np.arange(L - obs_len, L, dtype=np.int64)
    prefix_len = L - obs_len
    n_prefix_keep = max(1, m_slots - obs_len)
    if prefix_len <= n_prefix_keep:
        return K_hist.copy(), V_hist.copy(), np.zeros(L, dtype=np.float64)

    S = (Q_obs @ K_hist[:prefix_len].T) * scaling
    S -= np.max(S, axis=1, keepdims=True)
    P = np.exp(S)
    P /= np.maximum(np.sum(P, axis=1, keepdims=True), 1e-300)
    vote = np.mean(P, axis=0)
    # 1D average pooling kernel (SnapKV cluster preservation)
    ks = min(kernel_size, prefix_len)
    if ks > 1:
        pad = ks // 2
        padded = np.pad(vote, (pad, ks - 1 - pad), mode="edge")
        kernel = np.ones(ks, dtype=np.float64) / ks
        pooled = np.convolve(padded, kernel, mode="valid")[:prefix_len]
    else:
        pooled = vote
    top_pref = np.sort(np.argpartition(pooled, -n_prefix_keep)[-n_prefix_keep:])
    keep = np.concatenate([top_pref, keep_recent])
    return K_hist[keep], V_hist[keep], np.zeros(keep.size, dtype=np.float64)


def _fit_geometry_adaptive_capped_hybrid(
    K_hist: np.ndarray,
    V_hist: np.ndarray,
    Q_cal: np.ndarray,
    hist_imp: np.ndarray,
    target_bytes: int,
    scaling: float,
    rng: np.random.Generator,
    bytes_per_float_kv: int = 2,
    w_max: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, dict[str, Any]]:
    """Geometry-adaptive weight-capped 2-tier real-atom hybrid (S_E + capped S_C).

    Uses empirical attention entropy on Q_cal to shift budget toward exact atoms on sharp
    high-addressability heads and caps background atom weights at w_b <= w_max to prevent
    the +ln(w_b) logit-spike amplification identified in Workstream D.
    """
    L, d_k = K_hist.shape
    d_v = V_hist.shape[1]
    b_unw = (d_k + d_v) * bytes_per_float_kv
    b_w = b_unw + 4

    # Measure empirical selectivity (mean max_j p_j on Q_cal) to set exact-tier share
    S_cal = (Q_cal @ K_hist.T) * scaling
    S_cal -= np.max(S_cal, axis=1, keepdims=True)
    P_cal = np.exp(S_cal)
    P_cal /= np.maximum(np.sum(P_cal, axis=1, keepdims=True), 1e-300)
    sharpness = float(np.mean(np.max(P_cal, axis=1)))  # in (0, 1]
    # Sharp retrieval heads get up to 90% exact slots; diffuse/smooth heads use 65% exact + 35% episodic
    exact_share = float(np.clip(0.65 + 0.35 * sharpness, 0.65, 0.92))
    m_w = max(2, min(L, target_bytes // b_w))
    n_e = max(4, min(L, int(exact_share * m_w)))
    n_c = max(0, (target_bytes - n_e * b_unw) // b_w)

    # Causal exact set: 4 sinks + recent quarter + top historical attention
    n_rec = max(2, n_e // 4)
    e_set = set(range(min(4, L))) | set(range(max(0, L - n_rec), L))
    for idx in np.argsort(-hist_imp):
        if len(e_set) >= n_e:
            break
        e_set.add(int(idx))
    e_idx = np.array(sorted(e_set), dtype=np.int64)
    e_mask = np.zeros(L, dtype=bool)
    e_mask[e_idx] = True
    bg_idx = np.where(~e_mask)[0]

    K_e, V_e = K_hist[e_idx], V_hist[e_idx]
    lw_e = np.zeros(K_e.shape[0], dtype=np.float64)

    if bg_idx.size == 0 or n_c <= 0:
        used_bytes = int(K_e.shape[0] * b_unw)
        return K_e, V_e, lw_e, used_bytes, {"exact_share": exact_share, "n_exact": int(K_e.shape[0]), "n_epi": 0}

    m_c = min(n_c, bg_idx.size)
    Ck_bg, Cv_bg, lw_bg = _fit_haverbeck_protected_clustering(
        K_hist[bg_idx], V_hist[bg_idx], Q_cal, m_c, scaling, rng, n_proj_dirs=20
    )
    # Weight cap w_b <= w_max (prevents destructive +ln(20) logit spikes on sharp layers!)
    lw_bg_capped = np.minimum(lw_bg, math.log(max(w_max, 1.0)))
    used_bytes = int(K_e.shape[0] * b_unw + Ck_bg.shape[0] * b_w)
    return (
        np.vstack([K_e, Ck_bg]),
        np.vstack([V_e, Cv_bg]),
        np.concatenate([lw_e, lw_bg_capped]),
        used_bytes,
        {"exact_share": round(exact_share, 3), "w_max": w_max, "n_exact": int(K_e.shape[0]), "n_epi": int(Ck_bg.shape[0])},
    )


def _eval_oracle_3tier_hybrid(
    K_hist: np.ndarray,
    V_hist: np.ndarray,
    Q_test: np.ndarray,
    oracle_imp: np.ndarray,
    n_exact: int,
    n_epi_atoms: int,
    n_func_blocks: int,
    scaling: float,
    rng: np.random.Generator,
    *,
    func_proj_dim: int = 8,
    bytes_per_float_kv: int = 2,
    bytes_per_float_acc: int = 4,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Workstream F: Explicit 3-tier ORACLE partition S = S_exact + S_episodic + S_functional.

    - S_exact: top future-selective keys evaluated with exact kernel exp(q^T k * scaling).
    - S_episodic: next-tier mid-selectivity tokens compressed to positive weighted real atoms.
    - S_functional: lowest-selectivity tail partitioned into centered local blocks c_b with
      degree-1 projected Taylor moments (1 + (q^T U_b) (U_b^T (k - c_b)) * scaling),
      EXPLICITLY restoring every block-specific key-centering gauge exp(q^T c_b * scaling)
      inside the global additive (N, D) merge (falling back to positive order-0 centroid
      moment on queries where the linear Taylor denominator turns nonpositive!).
    - Counts EVERY byte honestly across all 10 Workstream F storage categories.
    """
    L, d_k = K_hist.shape
    d_v = V_hist.shape[1]
    n_q = Q_test.shape[0]
    order = np.argsort(-oracle_imp)

    e_idx = np.sort(order[: min(n_exact, L)])
    rem = order[min(n_exact, L) :]
    # Split remainder 50/50 between episodic tier and functional tail
    split_ef = rem.size // 2
    epi_raw_idx = np.sort(rem[:split_ef])
    func_raw_idx = np.sort(rem[split_ef:])

    # 1. Exact tier (N_E, D_E) in log-stabilized form
    K_e, V_e = K_hist[e_idx], V_hist[e_idx]
    F_e, lse_e = eval_weighted_atomic_state(Q_test, K_e, V_e, np.zeros(K_e.shape[0]), scaling)

    # 2. Episodic tier (positive weighted real atoms via Haverbeck ClusterReduce on epi_raw_idx)
    if epi_raw_idx.size > 0 and n_epi_atoms > 0:
        m_epi = min(n_epi_atoms, epi_raw_idx.size)
        K_c, V_c, lw_c = _fit_haverbeck_protected_clustering(
            K_hist[epi_raw_idx], V_hist[epi_raw_idx], Q_test, m_epi, scaling, rng, n_proj_dirs=16
        )
        F_c, lse_c = eval_weighted_atomic_state(Q_test, K_c, V_c, lw_c, scaling)
    else:
        K_c = np.zeros((0, d_k))
        F_c = np.zeros((n_q, d_v))
        lse_c = np.full(n_q, -np.inf)

    # 3. Functional tier: centered local blocks with projected degree-1 Taylor moments + gauge restoration!
    s_proj = min(func_proj_dim, d_k)
    n_blocks = min(max(1, n_func_blocks), max(1, func_raw_idx.size))
    func_block_radii = []
    nonpos_fallbacks = 0
    total_block_evals = 0
    # Accumulate functional tier in log-stabilized additive form across blocks
    block_lse_list = []
    block_F_list = []
    actual_blocks = 0
    actual_proj_floats = 0
    actual_moment_floats = 0

    if func_raw_idx.size > 0:
        K_f = K_hist[func_raw_idx]
        V_f = V_hist[func_raw_idx]
        if n_blocks == 1 or func_raw_idx.size <= n_blocks:
            labels = np.zeros(func_raw_idx.size, dtype=np.int64)
            centers = np.mean(K_f, axis=0, keepdims=True)
            n_blocks = 1
        else:
            km = MiniBatchKMeans(n_clusters=n_blocks, random_state=42, n_init=2, batch_size=256)
            labels = km.fit_predict(K_f)
            centers = km.cluster_centers_

        for b in range(n_blocks):
            idx_b = np.where(labels == b)[0]
            if idx_b.size == 0:
                continue
            actual_blocks += 1
            Kb = K_f[idx_b]
            Vb = V_f[idx_b]
            cb = centers[b]
            Rb = Kb - cb[None, :]  # residuals [n_b, d_k]
            sb = min(s_proj, idx_b.size, d_k)
            _, _, Vt_b = np.linalg.svd(Rb, full_matrices=False)
            Ub = Vt_b[:sb].T  # [d_k, sb]
            Zb = Rb @ Ub      # [n_b, sb]

            # Residual score radius rho_b on Q_test
            rho_b = float(np.max(np.abs((Q_test @ Rb.T) * scaling)))
            func_block_radii.append(rho_b)

            # Precomputed additive feature moments (degree 0 + degree 1 in sb dims -> feat_mult = 1 + sb)
            # Phi(z) = [1, z_1, ..., z_{sb}] -> D_mom [1+sb], N_mom [1+sb, d_v]
            D_mom_0 = float(idx_b.size)
            D_mom_1 = np.sum(Zb, axis=0)            # [sb]
            N_mom_0 = np.sum(Vb, axis=0)            # [d_v]
            N_mom_1 = Zb.T @ Vb                     # [sb, d_v]
            actual_proj_floats += d_k * sb
            actual_moment_floats += (1 + sb) * (d_v + 1)

            # Query-time evaluation WITH EXPLICIT GAUGE RESTORATION exp(q^T c_b * scaling)!
            gauge_log = (Q_test @ cb) * scaling             # [n_q]
            q_proj = (Q_test @ Ub) * scaling                # [n_q, sb]
            D_lin = D_mom_0 + q_proj @ D_mom_1              # [n_q]
            N_lin = N_mom_0[None, :] + q_proj @ N_mom_1     # [n_q, d_v]

            # Admissibility guard: fall back to positive degree-0 moment if linear approx goes <= 0
            bad = D_lin <= 1e-9
            nonpos_fallbacks += int(np.sum(bad))
            total_block_evals += n_q
            D_safe = np.where(bad, D_mom_0, D_lin)
            N_safe = np.where(bad[:, None], N_mom_0[None, :], N_lin)
            # Clamp normalized vector to admissible radius M_f if linear overshoot occurred
            F_b = N_safe / D_safe[:, None]
            M_f = float(np.max(np.linalg.norm(Vb, axis=1))) + 1e-12
            fnrm = np.linalg.norm(F_b, axis=1, keepdims=True)
            F_b = np.where(fnrm > M_f, F_b * (M_f / np.maximum(fnrm, 1e-12)), F_b)

            # Restored global log-partition of block b: log(exp(q^T c_b * s) * D_safe) = gauge_log + log(D_safe)
            lse_b = gauge_log + np.log(D_safe)
            block_lse_list.append(lse_b)
            block_F_list.append(F_b)

    # Global exact additive merge: S_hat = S_exact + S_episodic + sum_b S_functional,b
    all_lse = [lse_e, lse_c] + block_lse_list
    all_F = [F_e, F_c] + block_F_list
    lse_stack = np.vstack(all_lse)  # [n_comp, n_q]
    m_glob = np.max(lse_stack, axis=0)
    w_stack = np.where(np.isfinite(lse_stack), np.exp(lse_stack - m_glob[None, :]), 0.0)
    D_glob = np.maximum(np.sum(w_stack, axis=0), 1e-300)
    lse_glob = m_glob + np.log(D_glob)
    F_glob = np.zeros((n_q, d_v), dtype=np.float64)
    for ci, F_comp in enumerate(all_F):
        F_glob += w_stack[ci][:, None] * F_comp
    F_glob /= D_glob[:, None]

    # Complete Workstream F granular byte accounting (all 10 categories explicitly!)
    byte_breakdown = {
        "exact_kv_bytes": int(K_e.shape[0] * (d_k + d_v) * bytes_per_float_kv),
        "episodic_kv_bytes": int(K_c.shape[0] * (d_k + d_v) * bytes_per_float_kv),
        "episodic_weights_and_indices_bytes": int(K_c.shape[0] * (4 + 4)),   # fp32 weight + uint32 index
        "exact_indices_bytes": int(K_e.shape[0] * 4),                         # uint32 logical position
        "functional_block_centers_bytes": int(actual_blocks * d_k * bytes_per_float_kv),
        "functional_projection_matrices_bytes": int(actual_proj_floats * bytes_per_float_kv),
        "functional_feature_moments_bytes": int(actual_moment_floats * bytes_per_float_acc),
        "accumulator_precision_bytes_per_float": int(bytes_per_float_acc),
        "calibration_parameters_bytes": int(4 * (1 + actual_blocks)),         # scalar log_c + block radii
        "metadata_and_workspace_bytes": int(actual_blocks * 16 + (1 + s_proj) * (d_v + 1) * 4),
    }
    total_bytes = sum(v for k, v in byte_breakdown.items() if k != "accumulator_precision_bytes_per_float")
    byte_breakdown["total_bytes"] = int(total_bytes)

    meta = {
        "n_exact": int(K_e.shape[0]),
        "n_epi_atoms": int(K_c.shape[0]),
        "n_func_blocks": int(actual_blocks),
        "func_feature_multiplicity_per_block": int(1 + s_proj),
        "func_rho_max": round(float(max(func_block_radii)) if func_block_radii else 0.0, 4),
        "func_nonpositive_fallback_frac": round(nonpos_fallbacks / max(total_block_evals, 1), 5),
        "byte_breakdown": byte_breakdown,
    }
    return F_glob, lse_glob, meta


# =============================================================================
# Main Workstream D Evaluation Runner
# =============================================================================

def run_oracle_experiment(
    trace: LayerTrace,
    kv_head: int,
    *,
    cut_frac: float = 0.65,
    budget_frac: float = 0.20,
    seed: int = 20261207,
    bytes_per_float_kv: int = 2,
) -> dict[str, Any]:
    """Run all 11 Workstream D methods at identical encoded-byte budget on one (layer, KV head)."""
    rng = np.random.default_rng(seed + trace.layer_idx * 131 + kv_head)
    N = trace.seq_len
    T_cut = max(32, min(N - 16, int(cut_frac * N)))
    q_heads = trace.q_heads_for_kv(kv_head)
    d_k = trace.head_dim
    d_v = trace.v.shape[-1]

    K_hist = trace.k_post[kv_head, :T_cut].astype(np.float64)
    V_hist = trace.v[kv_head, :T_cut].astype(np.float64)
    K_suf_all = trace.k_post[kv_head, T_cut:N].astype(np.float64)
    V_suf_all = trace.v[kv_head, T_cut:N].astype(np.float64)
    M_val = float(np.max(np.linalg.norm(V_hist, axis=-1))) + 1e-12

    # Calibration queries: strictly historical q_t for t < T_cut across all GQA heads (subsampled <= 256)
    Q_hist_full = np.vstack([trace.q_post[qh, :T_cut].astype(np.float64) for qh in q_heads])
    cal_idx = np.linspace(0, Q_hist_full.shape[0] - 1, min(256, Q_hist_full.shape[0]), dtype=int)
    Q_cal = Q_hist_full[cal_idx]

    # Held-out future test queries: all q_t for t in [T_cut, N) per GQA head
    n_fut = N - T_cut
    Q_test_by_head = [trace.q_post[qh, T_cut:N].astype(np.float64) for qh in q_heads]
    Q_test_all = np.vstack(Q_test_by_head)  # [g * n_fut, d_k]

    # Compute exact prefix ground truth (F_pre_true, lse_pre_true) and realized causal suffix (F_suf, lse_suf)
    F_pre_true, lse_pre_true = eval_weighted_atomic_state(
        Q_test_all, K_hist, V_hist, np.zeros(T_cut), trace.scaling
    )
    # Realized common suffix X_suf(t) = tokens [T_cut .. t] for each test step t in [T_cut, N)
    Q_suf_stack = np.stack([trace.q_post[qh, T_cut:N] for qh in q_heads], axis=0)  # [g, n_fut, d_k]
    F_suf_3d, lse_suf_2d = chunked_causal_attention_and_lse(
        Q_suf_stack,
        trace.k_post[kv_head : kv_head + 1, T_cut:N],
        trace.v[kv_head : kv_head + 1, T_cut:N],
        trace.scaling,
    )
    F_suf_all = F_suf_3d.reshape(-1, d_v).astype(np.float64)
    lse_suf_all = lse_suf_2d.reshape(-1).astype(np.float64)
    F_cont_true = combine_prefix_and_suffix(F_pre_true, lse_pre_true, F_suf_all, lse_suf_all)

    # Exact byte budget
    bytes_unweighted_slot = (d_k + d_v) * bytes_per_float_kv
    bytes_weighted_slot = (d_k + d_v) * bytes_per_float_kv + 4  # +1 fp32 scalar weight/beta
    full_kv_bytes = T_cut * bytes_unweighted_slot
    target_bytes = max(4 * bytes_weighted_slot, int(budget_frac * full_kv_bytes))
    m_unw = max(2, min(T_cut, target_bytes // bytes_unweighted_slot))
    m_w = max(2, min(T_cut, target_bytes // bytes_weighted_slot))

    # Historical importance on Q_cal (causal!) and retrospective importance on Q_test_all (ORACLE ONLY!)
    S_cal = (Q_cal @ K_hist.T) * trace.scaling
    S_cal -= np.max(S_cal, axis=1, keepdims=True)
    A_cal = np.exp(S_cal)
    A_cal /= np.maximum(np.sum(A_cal, axis=1, keepdims=True), 1e-300)
    hist_imp = np.mean(A_cal, axis=0)
    hist_imp[: min(2, T_cut)] += 10.0  # protect 2 initial sinks

    oracle_imp = _max_softmax_weight_per_key(Q_test_all, K_hist, trace.scaling)  # max future attention weight across all GQA heads

    # Helper to evaluate any method's (F_hat, lse_hat) uniformly across all 7 Workstream D metrics
    def score_method(
        name: str,
        is_oracle: bool,
        F_hat: np.ndarray,
        lse_hat: np.ndarray,
        encoded_bytes: int,
        fit_ms: float,
        eval_ms: float,
        notes: str = "",
    ) -> dict[str, Any]:
        out_err = np.linalg.norm(F_pre_true - F_hat, axis=1)
        lse_err = np.abs(lse_pre_true - lse_hat)
        dapp_err = exact_append_distance_batch(F_pre_true, lse_pre_true, F_hat, lse_hat, M_val)
        F_cont_hat = combine_prefix_and_suffix(F_hat, lse_hat, F_suf_all, lse_suf_all)
        cont_err = np.linalg.norm(F_cont_true - F_cont_hat, axis=1)

        # Per-GQA-head worst-head metrics
        g = len(q_heads)
        out_by_h = out_err.reshape(g, n_fut)
        lse_by_h = lse_err.reshape(g, n_fut)
        dapp_by_h = dapp_err.reshape(g, n_fut)
        cont_by_h = cont_err.reshape(g, n_fut)

        return {
            "method": name,
            "is_oracle": is_oracle,
            "encoded_bytes": int(encoded_bytes),
            "byte_ratio_vs_full": round(encoded_bytes / max(full_kv_bytes, 1), 4),
            "within_budget": bool(encoded_bytes <= target_bytes or name == "full_kv"),
            "current_out_err_mean": float(np.mean(out_err)),
            "current_out_err_p95": float(np.quantile(out_err, 0.95)),
            "current_out_err_worst_head_mean": float(np.max(np.mean(out_by_h, axis=1))),
            "lse_err_mean": float(np.mean(lse_err)),
            "lse_err_p95": float(np.quantile(lse_err, 0.95)),
            "lse_err_worst_head_mean": float(np.max(np.mean(lse_by_h, axis=1))),
            "dapp_err_mean": float(np.mean(dapp_err)),
            "dapp_err_p95": float(np.quantile(dapp_err, 0.95)),
            "dapp_norm_p95": float(np.quantile(dapp_err, 0.95)) / M_val,
            "dapp_worst_head_mean": float(np.max(np.mean(dapp_by_h, axis=1))),
            "realized_suffix_err_mean": float(np.mean(cont_err)),
            "realized_suffix_err_p95": float(np.quantile(cont_err, 0.95)),
            "realized_suffix_worst_head_mean": float(np.max(np.mean(cont_by_h, axis=1))),
            "fit_ms": round(fit_ms, 3),
            "eval_ms": round(eval_ms, 3),
            "notes": notes,
        }

    reports = []

    # 1. Full KV
    t0 = time.perf_counter()
    F_fk, lse_fk = eval_weighted_atomic_state(Q_test_all, K_hist, V_hist, np.zeros(T_cut), trace.scaling)
    t1 = time.perf_counter()
    reports.append(score_method("full_kv", False, F_fk, lse_fk, full_kv_bytes, 0.0, (t1 - t0) * 1e3))

    # 2. Random retention (unweighted)
    t0 = time.perf_counter()
    rand_idx = np.sort(rng.choice(T_cut, size=m_unw, replace=False))
    t1 = time.perf_counter()
    F_r, lse_r = eval_weighted_atomic_state(
        Q_test_all, K_hist[rand_idx], V_hist[rand_idx], np.zeros(m_unw), trace.scaling
    )
    t2 = time.perf_counter()
    reports.append(score_method(
        "random_retention", False, F_r, lse_r, m_unw * bytes_unweighted_slot,
        (t1 - t0) * 1e3, (t2 - t1) * 1e3
    ))

    # 3. Attention-based eviction (unweighted, causal)
    t0 = time.perf_counter()
    ev_idx = np.sort(np.argpartition(hist_imp, -m_unw)[-m_unw:])
    t1 = time.perf_counter()
    F_ev, lse_ev = eval_weighted_atomic_state(
        Q_test_all, K_hist[ev_idx], V_hist[ev_idx], np.zeros(m_unw), trace.scaling
    )
    t2 = time.perf_counter()
    reports.append(score_method(
        "attn_eviction", False, F_ev, lse_ev, m_unw * bytes_unweighted_slot,
        (t1 - t0) * 1e3, (t2 - t1) * 1e3
    ))

    # 4. Uniformly reweighted eviction (random + exact mass weight L/m, 1 shared scalar weight = +4B)
    t0 = time.perf_counter()
    m_urew = max(2, min(T_cut, (target_bytes - 4) // bytes_unweighted_slot))
    ur_idx = np.sort(rng.choice(T_cut, size=m_urew, replace=False))
    lw_ur = np.full(m_urew, math.log(T_cut / float(m_urew)))
    t1 = time.perf_counter()
    F_ur, lse_ur = eval_weighted_atomic_state(
        Q_test_all, K_hist[ur_idx], V_hist[ur_idx], lw_ur, trace.scaling
    )
    t2 = time.perf_counter()
    reports.append(score_method(
        "uniform_reweighted_eviction", False, F_ur, lse_ur, m_urew * bytes_unweighted_slot + 4,
        (t1 - t0) * 1e3, (t2 - t1) * 1e3
    ))

    # 5. Attention Matching (Zweiger et al., ICML 2026)
    t0 = time.perf_counter()
    Ck_am, Cv_am, beta_am = _fit_attention_matching(K_hist, V_hist, Q_cal, m_w, trace.scaling)
    t1 = time.perf_counter()
    F_am, lse_am = eval_weighted_atomic_state(Q_test_all, Ck_am, Cv_am, beta_am, trace.scaling)
    t2 = time.perf_counter()
    reports.append(score_method(
        "attention_matching", False, F_am, lse_am, Ck_am.shape[0] * bytes_weighted_slot,
        (t1 - t0) * 1e3, (t2 - t1) * 1e3, notes="Zweiger et al. ICML 2026 (RMS keys + NNLS beta + OLS C_v)"
    ))

    # 6. BalanceKV (Kochetkova et al., NeurIPS 2025)
    t0 = time.perf_counter()
    Ck_bk, Cv_bk, lw_bk = _fit_balancekv(K_hist, V_hist, m_w, trace.scaling, rng)
    t1 = time.perf_counter()
    F_bk, lse_bk = eval_weighted_atomic_state(Q_test_all, Ck_bk, Cv_bk, lw_bk, trace.scaling)
    t2 = time.perf_counter()
    reports.append(score_method(
        "balancekv", False, F_bk, lse_bk, Ck_bk.shape[0] * bytes_weighted_slot,
        (t1 - t0) * 1e3, (t2 - t1) * 1e3, notes="Kochetkova et al. NeurIPS 2025 (SoftmaxBalance halving + dyadic weights)"
    ))

    # 7. Haverbeck et al. Protected Clustering (NeurIPS 2026)
    t0 = time.perf_counter()
    Ck_hv, Cv_hv, lw_hv = _fit_haverbeck_protected_clustering(K_hist, V_hist, Q_cal, m_w, trace.scaling, rng)
    t1 = time.perf_counter()
    F_hv, lse_hv = eval_weighted_atomic_state(Q_test_all, Ck_hv, Cv_hv, lw_hv, trace.scaling)
    t2 = time.perf_counter()
    reports.append(score_method(
        "haverbeck_protected_clustering", False, F_hv, lse_hv, Ck_hv.shape[0] * bytes_weighted_slot,
        (t1 - t0) * 1e3, (t2 - t1) * 1e3, notes="Haverbeck et al. NeurIPS 2026 (Alg. 6 ClusterReduce heavy + sliced)"
    ))

    # 8. Pure recurrent feature approximation (Performer FAVOR+ positive random features, exact byte match)
    # Persistent storage: k_bar (d_k*2) + seed (4) + k_shift (4) + moments (r * (d_v + 1) * 4)
    feat_overhead = d_k * 2 + 8
    r_favor = max(4, (target_bytes - feat_overhead) // (4 * (d_v + 1)))
    t0 = time.perf_counter()
    F_fv, lse_fv = _fit_and_eval_favor_plus(K_hist, V_hist, Q_test_all, r_favor, trace.scaling, rng)
    t1 = time.perf_counter()
    favor_bytes = feat_overhead + r_favor * (d_v + 1) * 4
    reports.append(score_method(
        "pure_recurrent_favor_plus", False, F_fv, lse_fv, favor_bytes,
        0.0, (t1 - t0) * 1e3, notes=f"Centered FAVOR+ ORF with r={r_favor} positive features"
    ))

    # Split hybrid budget: 75% of slots to exact protected S_E, 25% of slots to clustered background S_C
    n_exact_hyb = max(2, int(0.75 * m_w))
    n_cl_hyb = max(1, m_w - n_exact_hyb)
    # Adjust exact slot count slightly since exact atoms don't need 4-byte weight
    hyb_exact_bytes = n_exact_hyb * bytes_unweighted_slot
    n_cl_hyb = max(1, (target_bytes - hyb_exact_bytes) // bytes_weighted_slot)

    # 9. [ORACLE] Retrospective exact/background partition (exact top future atoms + unweighted bg eviction)
    t0 = time.perf_counter()
    or_idx = np.sort(np.argpartition(oracle_imp, -m_unw)[-m_unw:])
    t1 = time.perf_counter()
    F_oe, lse_oe = eval_weighted_atomic_state(
        Q_test_all, K_hist[or_idx], V_hist[or_idx], np.zeros(m_unw), trace.scaling
    )
    t2 = time.perf_counter()
    reports.append(score_method(
        "oracle_exact_bg_partition", True, F_oe, lse_oe, m_unw * bytes_unweighted_slot,
        (t1 - t0) * 1e3, (t2 - t1) * 1e3, notes="ORACLE top-future exact retention (no bg summary)"
    ))

    # 10. [ORACLE] Retrospective hybrid with positive weighted background + projective mass calibration
    t0 = time.perf_counter()
    or_exact_idx = np.sort(np.argpartition(oracle_imp, -n_exact_hyb)[-n_exact_hyb:])
    # Oracle calibrates background weights on Q_test_all (optimistic upper bound on hybrid feasibility!)
    K_oh, V_oh, lw_oh, meta_oh = _build_clustered_hybrid(
        K_hist, V_hist, Q_test_all, or_exact_idx, n_cl_hyb, trace.scaling, True, seed
    )
    t1 = time.perf_counter()
    F_oh, lse_oh = eval_weighted_atomic_state(Q_test_all, K_oh, V_oh, lw_oh, trace.scaling)
    t2 = time.perf_counter()
    oh_bytes = meta_oh["n_exact"] * bytes_unweighted_slot + meta_oh["n_bg_atoms"] * bytes_weighted_slot
    reports.append(score_method(
        "oracle_hybrid_calibrated", True, F_oh, lse_oh, oh_bytes,
        (t1 - t0) * 1e3, (t2 - t1) * 1e3,
        notes=f"ORACLE hybrid: {meta_oh['n_exact']} exact + {meta_oh['n_bg_atoms']} calibrated positive bg atoms"
    ))

    # 11. Online historical-only candidate hybrid admission (strictly causal at T_cut!)
    t0 = time.perf_counter()
    # Combine historical attention score + ellipsoid envelope norm score to protect potential needles
    mu_q = np.mean(Q_cal, axis=0)
    Qc = Q_cal - mu_q[None, :]
    cov_q = (Qc.T @ Qc) / max(Qc.shape[0] - 1, 1) + 1e-4 * np.eye(d_k)
    ev, U = np.linalg.eigh(cov_q)
    ev = np.maximum(ev, 1e-6)
    Sigma_half = U * np.sqrt(ev)[None, :]
    kappa_95 = float(np.quantile(np.linalg.norm(Qc @ (U * (1.0 / np.sqrt(ev))[None, :]), axis=1), 0.95))
    env_score = (K_hist @ mu_q + kappa_95 * np.linalg.norm(K_hist @ Sigma_half, axis=1)) * trace.scaling
    # Allocate 75% of S_E to top historical attention (incl. sinks) and 25% to top envelope/key-norm outliers
    n_e_hist = max(2, int(0.75 * n_exact_hyb))
    n_e_env = max(0, n_exact_hyb - n_e_hist)
    sel_e_set = set(int(i) for i in np.argpartition(hist_imp, -n_e_hist)[-n_e_hist:])
    if n_e_env > 0:
        for idx in np.argsort(-env_score):
            if len(sel_e_set) >= n_exact_hyb:
                break
            sel_e_set.add(int(idx))
    cand_exact_idx = np.array(sorted(sel_e_set), dtype=np.int64)
    K_ch, V_ch, lw_ch, meta_ch = _build_clustered_hybrid(
        K_hist, V_hist, Q_cal, cand_exact_idx, n_cl_hyb, trace.scaling, True, seed
    )
    t1 = time.perf_counter()
    F_ch, lse_ch = eval_weighted_atomic_state(Q_test_all, K_ch, V_ch, lw_ch, trace.scaling)
    t2 = time.perf_counter()
    ch_bytes = meta_ch["n_exact"] * bytes_unweighted_slot + meta_ch["n_bg_atoms"] * bytes_weighted_slot
    reports.append(score_method(
        "online_historical_hybrid", False, F_ch, lse_ch, ch_bytes,
        (t1 - t0) * 1e3, (t2 - t1) * 1e3,
        notes=f"Causal hybrid: {meta_ch['n_exact']} exact (hist+env) + {meta_ch['n_bg_atoms']} calibrated bg atoms"
    ))

    # 12. Sliding-window retention (StreamingLLM-style: 4 initial sinks + most recent window)
    t0 = time.perf_counter()
    n_sw_sinks = min(4, m_unw // 2)
    n_sw_rec = max(1, m_unw - n_sw_sinks)
    sw_idx = np.unique(np.concatenate([np.arange(n_sw_sinks), np.arange(max(0, T_cut - n_sw_rec), T_cut)]))
    t1 = time.perf_counter()
    F_sw, lse_sw = eval_weighted_atomic_state(
        Q_test_all, K_hist[sw_idx], V_hist[sw_idx], np.zeros(sw_idx.size), trace.scaling
    )
    t2 = time.perf_counter()
    reports.append(score_method(
        "sliding_window", False, F_sw, lse_sw, sw_idx.size * bytes_unweighted_slot,
        (t1 - t0) * 1e3, (t2 - t1) * 1e3, notes="StreamingLLM-style 4 sinks + recent window"
    ))

    # 13. SnapKV (recent observation window + 1D pooled attention selection)
    t0 = time.perf_counter()
    obs_len = min(32, max(4, T_cut // 8))
    Q_obs = np.vstack([trace.q_post[qh, T_cut - obs_len : T_cut].astype(np.float64) for qh in q_heads])
    K_sk, V_sk, lw_sk = _fit_snapkv(K_hist, V_hist, Q_obs, m_unw, trace.scaling)
    t1 = time.perf_counter()
    F_sk, lse_sk = eval_weighted_atomic_state(Q_test_all, K_sk, V_sk, lw_sk, trace.scaling)
    t2 = time.perf_counter()
    reports.append(score_method(
        "snapkv", False, F_sk, lse_sk, K_sk.shape[0] * bytes_unweighted_slot,
        (t1 - t0) * 1e3, (t2 - t1) * 1e3, notes="SnapKV (observation window + 1D pooled attention)"
    ))

    # 14. Quantized KV (4-bit KIVI-style: per-channel K + per-token V; fixed ~0.31x full KV bytes!)
    t0 = time.perf_counter()
    K_q4, b_kq4 = _quantize_affine_grouped(K_hist, bits=4, axis=0, group_size=32)
    V_q4, b_vq4 = _quantize_affine_grouped(V_hist, bits=4, axis=1, group_size=32)
    t1 = time.perf_counter()
    F_q4, lse_q4 = eval_weighted_atomic_state(Q_test_all, K_q4, V_q4, np.zeros(T_cut), trace.scaling)
    t2 = time.perf_counter()
    reports.append(score_method(
        "quantized_kv_4bit", False, F_q4, lse_q4, b_kq4 + b_vq4,
        (t1 - t0) * 1e3, (t2 - t1) * 1e3, notes="KIVI-style 4-bit per-channel K + per-token V (group=32)"
    ))

    # 15. Quantized KV (2-bit KIVI-style: ~0.19x full KV bytes — matches 20% budget while keeping ALL keys!)
    t0 = time.perf_counter()
    K_q2, b_kq2 = _quantize_affine_grouped(K_hist, bits=2, axis=0, group_size=32)
    V_q2, b_vq2 = _quantize_affine_grouped(V_hist, bits=2, axis=1, group_size=32)
    t1 = time.perf_counter()
    F_q2, lse_q2 = eval_weighted_atomic_state(Q_test_all, K_q2, V_q2, np.zeros(T_cut), trace.scaling)
    t2 = time.perf_counter()
    reports.append(score_method(
        "quantized_kv_2bit", False, F_q2, lse_q2, b_kq2 + b_vq2,
        (t1 - t0) * 1e3, (t2 - t1) * 1e3, notes="KIVI-style 2-bit per-channel K + per-token V (group=32)"
    ))

    # 16. Geometry-adaptive weight-capped 2-tier real-atom hybrid (causal)
    t0 = time.perf_counter()
    K_ga, V_ga, lw_ga, b_ga, meta_ga = _fit_geometry_adaptive_capped_hybrid(
        K_hist, V_hist, Q_cal, hist_imp, target_bytes, trace.scaling, rng,
        bytes_per_float_kv=bytes_per_float_kv, w_max=4.0,
    )
    t1 = time.perf_counter()
    F_ga, lse_ga = eval_weighted_atomic_state(Q_test_all, K_ga, V_ga, lw_ga, trace.scaling)
    t2 = time.perf_counter()
    reports.append(score_method(
        "geometry_adaptive_capped_hybrid", False, F_ga, lse_ga, b_ga,
        (t1 - t0) * 1e3, (t2 - t1) * 1e3,
        notes=f"Causal geometry-adaptive weight-capped S_E+S_C ({meta_ga})"
    ))

    # 17. [ORACLE] Explicit 3-tier S_exact + S_episodic + S_functional (gauge-restored + full 10-part byte audit)
    t0 = time.perf_counter()
    F_3t, lse_3t, meta_3t = _eval_oracle_3tier_hybrid(
        K_hist, V_hist, Q_test_all, oracle_imp,
        n_exact=max(2, n_exact_hyb // 2),
        n_epi_atoms=max(2, n_cl_hyb),
        n_func_blocks=4,
        scaling=trace.scaling, rng=rng,
        func_proj_dim=min(8, d_k),
        bytes_per_float_kv=bytes_per_float_kv,
    )
    t1 = time.perf_counter()
    rec_3t = score_method(
        "oracle_3tier_gauge_restored", True, F_3t, lse_3t, meta_3t["byte_breakdown"]["total_bytes"],
        (t1 - t0) * 1e3, 0.0,
        notes=(
            f"ORACLE 3-tier S_E+S_C+S_R (n_E={meta_3t['n_exact']}, n_C={meta_3t['n_epi_atoms']}, "
            f"B_R={meta_3t['n_func_blocks']}, rho_max={meta_3t['func_rho_max']}, "
            f"nonpos_fallback={meta_3t['func_nonpositive_fallback_frac']:.2%})"
        ),
    )
    rec_3t["byte_breakdown"] = meta_3t["byte_breakdown"]
    reports.append(rec_3t)

    return {
        "model_id": trace.model_id,
        "doc_id": trace.doc_id,
        "layer_idx": trace.layer_idx,
        "kv_head": kv_head,
        "T_cut": T_cut,
        "n_future_steps": n_fut,
        "gqa_group_size": len(q_heads),
        "M_value_norm_max": M_val,
        "full_kv_bytes_fp16": int(full_kv_bytes),
        "target_bytes": int(target_bytes),
        "budget_frac": budget_frac,
        "methods": reports,
    }


def measure_head_rate_distortion(
    trace: LayerTrace,
    kv_head: int,
    *,
    budgets: tuple[float, ...] = (0.05, 0.10, 0.20, 0.35, 0.50),
    cut_frac: float = 0.65,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Workstream D Item 12: Head-specific empirical compression rate-distortion curves.

    Evaluates unweighted attention eviction, CAST-dH-calibrated attention eviction,
    SnapKV, and Attention Matching across multiple byte budgets on one (layer, kv_head).
    """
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
    Q_test = np.vstack(Q_test_by_h)

    F_cal_true, lse_cal_true = eval_weighted_atomic_state(Q_cal, K_hist, V_hist, np.zeros(T_cut), trace.scaling)
    F_test_true, lse_test_true = eval_weighted_atomic_state(Q_test, K_hist, V_hist, np.zeros(T_cut), trace.scaling)
    S_cal = (Q_cal @ K_hist.T) * trace.scaling
    log_smax_cal = math.log(max(n_fut, 1)) + np.max(S_cal, axis=1)
    S_cal_shift = S_cal - np.max(S_cal, axis=1, keepdims=True)
    A_cal = np.exp(S_cal_shift)
    A_cal /= np.maximum(np.sum(A_cal, axis=1, keepdims=True), 1e-300)
    hist_imp = np.mean(A_cal, axis=0)
    hist_imp[: min(2, T_cut)] += 10.0

    # Realized causal suffix
    Q_suf_stack = np.stack([trace.q_post[qh, T_cut:N] for qh in q_heads], axis=0)
    F_suf_3d, lse_suf_2d = chunked_causal_attention_and_lse(
        Q_suf_stack,
        trace.k_post[kv_head : kv_head + 1, T_cut:N],
        trace.v[kv_head : kv_head + 1, T_cut:N],
        trace.scaling,
    )
    F_suf_all = F_suf_3d.reshape(-1, trace.v.shape[-1]).astype(np.float64)
    lse_suf_all = lse_suf_2d.reshape(-1).astype(np.float64)
    F_cont_true = combine_prefix_and_suffix(F_test_true, lse_test_true, F_suf_all, lse_suf_all)

    d_k, d_v = trace.head_dim, trace.v.shape[-1]
    b_unw = (d_k + d_v) * 2
    b_w = b_unw + 4
    full_bytes = T_cut * b_unw

    curve: dict[str, list[dict[str, float]]] = {
        "attn_eviction": [],
        "attn_eviction_cast_dH": [],
        "attention_matching": [],
    }
    for bf in budgets:
        t_bytes = max(4 * b_w, int(bf * full_bytes))
        m_unw = max(2, min(T_cut, t_bytes // b_unw))
        m_w = max(2, min(T_cut, t_bytes // b_w))

        def summarize(Fh: np.ndarray, lseh: np.ndarray, actual_b: int) -> dict[str, float]:
            Fc = combine_prefix_and_suffix(Fh, lseh, F_suf_all, lse_suf_all)
            return {
                "budget_frac": bf,
                "byte_ratio": round(actual_b / max(full_bytes, 1), 4),
                "out_err_mean": round(float(np.mean(np.linalg.norm(F_test_true - Fh, axis=1))), 5),
                "lse_err_mean": round(float(np.mean(np.abs(lse_test_true - lseh))), 5),
                "dapp_p95": round(float(np.quantile(exact_append_distance_batch(F_test_true, lse_test_true, Fh, lseh, M_val), 0.95)), 5),
                "suffix_err_mean": round(float(np.mean(np.linalg.norm(F_cont_true - Fc, axis=1))), 5),
            }

        ev_idx = np.sort(np.argpartition(hist_imp, -m_unw)[-m_unw:])
        F_ev, lse_ev = eval_weighted_atomic_state(Q_test, K_hist[ev_idx], V_hist[ev_idx], np.zeros(m_unw), trace.scaling)
        curve["attn_eviction"].append(summarize(F_ev, lse_ev, m_unw * b_unw))

        F_cal_ev, lse_cal_ev = eval_weighted_atomic_state(Q_cal, K_hist[ev_idx], V_hist[ev_idx], np.zeros(m_unw), trace.scaling)
        cal_dh = calibrate_minimax_dH_direct(F_cal_true, lse_cal_true, F_cal_ev, lse_cal_ev, M_val, log_smax=log_smax_cal)
        curve["attn_eviction_cast_dH"].append(summarize(F_ev, lse_ev + cal_dh.log_c, m_unw * b_unw + 4))

        Ck_am, Cv_am, bt_am = _fit_attention_matching(K_hist, V_hist, Q_cal, m_w, trace.scaling)
        F_am, lse_am = eval_weighted_atomic_state(Q_test, Ck_am, Cv_am, bt_am, trace.scaling)
        curve["attention_matching"].append(summarize(F_am, lse_am, Ck_am.shape[0] * b_w))

    return {
        "layer_idx": trace.layer_idx,
        "kv_head": kv_head,
        "T_cut": T_cut,
        "budgets": list(budgets),
        "curves": curve,
    }
