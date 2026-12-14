"""Workstreams C2-C6: CAST Memory Atlas Diagnostic Suite.

Implements chunked, O(B_q * B_k)-memory diagnostics (never materializing full N x N
attention matrices) explicitly accounting for GQA shared KV heads and causal legality:
  C2: Empirical score geometry (norms, signed/abs score tails, outliers, max weight,
      entropy, effective support, top-k mass, age/context stratification).
  C3: Empirical selective addressability R_hat_alpha (full history & background partitions,
      jointly relevant vs individually addressable, A2 implied separable rank bounds).
  C4: Delayed importance experiment (6 causal admission policies + retrospective oracle,
      false-safe admission rate, delayed retrieval lag, output/LSE/append-observational error).
  C5: Joint query-key feature complexity (SVD of A and gauge-centered W, stable/effective rank,
      held-out score & relative kernel error, PCA vs joint vs cluster-local vs centered poly).
  C6: Cluster-local feature economics (residual score radius, required Taylor degree,
      feature multiplicity, exact encoded byte budgets vs full KV cache, viability rejection).
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
from sklearn.cluster import MiniBatchKMeans
import torch

from .trace_capture import LayerTrace


def _quantiles(arr: np.ndarray, qs: Sequence[float] = (0.5, 0.9, 0.99, 0.999)) -> dict[str, float]:
    if arr.size == 0:
        return {f"p{q*100:g}": float("nan") for q in qs} | {"min": float("nan"), "max": float("nan"), "mean": float("nan")}
    vals = np.quantile(arr, qs)
    out = {f"p{q*100:g}": float(v) for q, v in zip(qs, vals)}
    out["min"] = float(np.min(arr))
    out["max"] = float(np.max(arr))
    out["mean"] = float(np.mean(arr))
    return out


def _beta_a2(alpha: float, gamma: float) -> float:
    num = (1.0 - gamma) * alpha
    return num / (num + (1.0 + gamma) * (1.0 - alpha))


def exact_append_distance_pointwise(
    N_true: np.ndarray,
    D_true: float,
    N_hat: np.ndarray,
    D_hat: float,
    M: float,
) -> float:
    """Exact relaxed append-observational distance d_app(S, S_hat; q) from Paper I Prop. 4 Eq. (301).

    d_app(S, S_hat; q) = sup_{t >= 0} ( ||alpha F - alpha_hat F_hat||_2 + M |alpha - alpha_hat| ),
    where alpha = D/(D+t), alpha_hat = D_hat/(D_hat+t).
    Evaluated over a dense logarithmic grid bracketing 0, D, D_hat, sqrt(D*D_hat), and infinity.
    """
    if D_true <= 0 or D_hat <= 0 or not np.isfinite(D_true) or not np.isfinite(D_hat):
        return 2.0 * M
    F = N_true / D_true
    Fh = N_hat / D_hat
    e0 = float(np.linalg.norm(F - Fh))
    if abs(D_true - D_hat) <= 1e-14 * max(D_true, D_hat):
        return e0
    t_star = math.sqrt(D_true * D_hat)
    # Dense grid around t_star plus 0 and extreme scales
    ts = np.concatenate([[0.0], t_star * np.geomspace(1e-4, 1e4, 65)])
    a = D_true / (D_true + ts)
    ah = D_hat / (D_hat + ts)
    vec_diff = a[:, None] * F[None, :] - ah[:, None] * Fh[None, :]
    norms = np.linalg.norm(vec_diff, axis=1) + M * np.abs(a - ah)
    return float(np.max(norms))


def exact_append_distance_batch(
    F_true: np.ndarray,
    lse_true: np.ndarray,
    F_hat: np.ndarray,
    lse_hat: np.ndarray,
    M: float,
) -> np.ndarray:
    """Vectorized exact d_app over a batch of Q queries using log-denominators (overflow-safe!).

    Uses gauge invariance: dividing both D and D_hat by sqrt(D * D_hat) gives
    d = exp((lse_true - lse_hat)/2), d_hat = exp((lse_hat - lse_true)/2), so t^* = 1!
    """
    n_q = F_true.shape[0]
    delta = np.clip(lse_true - lse_hat, -500.0, 500.0)  # [Q]
    # Gauge-invariant scaled denominators: d * d_hat = 1
    d = np.exp(0.5 * delta)       # [Q]
    dh = np.exp(-0.5 * delta)     # [Q]
    ts = np.concatenate([[0.0], np.geomspace(1e-3, 1e3, 41)])  # [T_grid]
    a = d[:, None] / (d[:, None] + ts[None, :])       # [Q, T_grid]
    ah = dh[:, None] / (dh[:, None] + ts[None, :])    # [Q, T_grid]
    # ||a F - ah Fh||_2^2 = a^2 ||F||^2 + ah^2 ||Fh||^2 - 2 a ah (F . Fh)
    f2 = np.sum(F_true * F_true, axis=1)[:, None]
    fh2 = np.sum(F_hat * F_hat, axis=1)[:, None]
    ffh = np.sum(F_true * F_hat, axis=1)[:, None]
    sq = np.maximum(0.0, a * a * f2 + ah * ah * fh2 - 2.0 * a * ah * ffh)
    vals = np.sqrt(sq) + M * np.abs(a - ah)
    out = np.max(vals, axis=1)
    # Mark invalid rows
    bad = ~np.isfinite(lse_hat) | ~np.isfinite(lse_true)
    out = np.where(bad, 2.0 * M, out)
    return out


# =============================================================================
# C2: Empirical Score Geometry
# =============================================================================

def measure_score_geometry(
    trace: LayerTrace,
    kv_head: int,
    *,
    max_sampled_queries: int = 256,
    k_chunk: int = 256,
    seed: int = 0,
) -> dict[str, Any]:
    """C2: Measure score geometry per (layer, KV head) across all associated GQA query heads."""
    rng = np.random.default_rng(seed + trace.layer_idx * 97 + kv_head)
    N = trace.seq_len
    q_heads = trace.q_heads_for_kv(kv_head)
    K_post = trace.k_post[kv_head].astype(np.float64)
    K_pre = trace.k_pre[kv_head].astype(np.float64)
    Q_post_grp = trace.q_post[q_heads].astype(np.float64)  # [g, N, d]
    Q_pre_grp = trace.q_pre[q_heads].astype(np.float64)

    # 1. Norms (pre-RoPE and post-RoPE)
    k_norms_pre = np.linalg.norm(K_pre, axis=-1)
    k_norms_post = np.linalg.norm(K_post, axis=-1)
    q_norms_pre = np.linalg.norm(Q_pre_grp, axis=-1).ravel()
    q_norms_post = np.linalg.norm(Q_post_grp, axis=-1).ravel()

    # Deterministic query row sampling (stratified across sequence positions so age variation is covered)
    if N <= max_sampled_queries:
        q_indices = np.arange(N)
    else:
        q_indices = np.unique(np.linspace(max(1, N // 32), N - 1, max_sampled_queries, dtype=int))

    # Reservoir / exact chunked collection over sampled queries (strictly O(|q_indices| * k_chunk))
    signed_samples = []
    max_weights = []
    entropies = []
    eff_supports = []
    topk_masses = {1: [], 4: [], 16: [], 64: []}
    # Age/context buckets: early (<N/3), mid ([N/3, 2N/3)), late (>=2N/3)
    age_max_scores = {"early": [], "mid": [], "late": []}
    age_entropies = {"early": [], "mid": [], "late": []}
    # Tail mass excluded by recency window (keep 4 sinks + last 15% tokens)
    recency_excluded_mass = []

    pos_outlier_gt8 = 0
    neg_outlier_ltm8 = 0
    total_causal_pairs = 0

    for q_h_local, q_h_global in enumerate(q_heads):
        Q_h = Q_post_grp[q_h_local]
        lse_h = trace.lse[q_h_global]
        for t in q_indices:
            q_vec = Q_h[t]
            lse_t = lse_h[t]
            # Evaluate scores in chunks over j in [0, t]
            n_vis = int(t) + 1
            total_causal_pairs += n_vis
            max_p = 0.0
            ent = 0.0
            max_s = -np.inf
            # Keep top-64 weights via streaming merge across chunks
            top_p = np.zeros(0, dtype=np.float64)
            # Recency rule: keep sinks {0..3} + recent window of size max(16, int(0.15*n_vis))
            win = max(16, int(0.15 * n_vis))
            excl_mass = 0.0

            for k0 in range(0, n_vis, k_chunk):
                k1 = min(n_vis, k0 + k_chunk)
                s_blk = (K_post[k0:k1] @ q_vec) * trace.scaling
                pos_outlier_gt8 += int(np.sum(s_blk > 8.0))
                neg_outlier_ltm8 += int(np.sum(s_blk < -8.0))
                max_s = max(max_s, float(np.max(s_blk)))
                p_blk = np.exp(s_blk - lse_t)
                max_p = max(max_p, float(np.max(p_blk)))
                ent -= float(np.sum(p_blk * np.log(np.maximum(p_blk, 1e-300))))

                # Update top-64
                comb = np.concatenate([top_p, p_blk])
                if comb.size > 64:
                    part_idx = np.argpartition(comb, -64)[-64:]
                    top_p = comb[part_idx]
                else:
                    top_p = comb

                # Recency excluded mass
                js = np.arange(k0, k1)
                kept_mask = (js < 4) | (js >= n_vis - win)
                excl_mass += float(np.sum(p_blk[~kept_mask]))

                # Subsample signed scores for quantile estimation (keep up to ~64 per query-chunk)
                if s_blk.size <= 32:
                    signed_samples.append(s_blk)
                else:
                    sub = rng.choice(s_blk, size=32, replace=False)
                    # Always include chunk min and max so extremes are faithfully represented
                    signed_samples.append(np.concatenate([sub, [s_blk.min(), s_blk.max()]]))

            top_sorted = np.sort(top_p)[::-1]
            for kk in topk_masses:
                topk_masses[kk].append(float(np.sum(top_sorted[: min(kk, top_sorted.size)])))

            max_weights.append(max_p)
            entropies.append(ent)
            eff_supports.append(math.exp(ent))
            recency_excluded_mass.append(excl_mass)

            bucket = "early" if t < N / 3 else ("mid" if t < 2 * N / 3 else "late")
            age_max_scores[bucket].append(max_s)
            age_entropies[bucket].append(ent)

    all_signed = np.concatenate(signed_samples) if signed_samples else np.array([0.0])
    all_abs = np.abs(all_signed)
    p99_hi = float(np.quantile(all_signed, 0.99))
    p01_lo = float(np.quantile(all_signed, 0.01))
    pos_outliers = all_signed[all_signed >= p99_hi]
    neg_outliers = all_signed[all_signed <= p01_lo]

    return {
        "layer_idx": trace.layer_idx,
        "kv_head": kv_head,
        "q_heads": q_heads,
        "seq_len": N,
        "sampled_queries_per_head": int(q_indices.size),
        "q_norm_pre": _quantiles(q_norms_pre),
        "q_norm_post": _quantiles(q_norms_post),
        "k_norm_pre": _quantiles(k_norms_pre),
        "k_norm_post": _quantiles(k_norms_post),
        "signed_score": _quantiles(all_signed, (0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999)),
        "abs_score": _quantiles(all_abs, (0.5, 0.9, 0.99, 0.999)),
        "positive_tail_ge_p99": _quantiles(pos_outliers, (0.5, 0.9, 0.99)),
        "negative_tail_le_p01": _quantiles(neg_outliers, (0.01, 0.1, 0.5)),
        "frac_score_gt_8": pos_outlier_gt8 / max(total_causal_pairs, 1),
        "frac_score_lt_neg8": neg_outlier_ltm8 / max(total_causal_pairs, 1),
        "max_attn_weight": _quantiles(np.array(max_weights)),
        "attn_entropy": _quantiles(np.array(entropies)),
        "eff_support_exp_H": _quantiles(np.array(eff_supports)),
        "topk_mass_mean": {str(k): float(np.mean(v)) for k, v in topk_masses.items()},
        "topk_mass_p10": {str(k): float(np.quantile(v, 0.10)) for k, v in topk_masses.items()},
        "recency_rule_excluded_mass": _quantiles(np.array(recency_excluded_mass)),
        "context_age_variation": {
            b: {
                "max_score_mean": float(np.mean(age_max_scores[b])) if age_max_scores[b] else float("nan"),
                "entropy_mean": float(np.mean(age_entropies[b])) if age_entropies[b] else float("nan"),
            }
            for b in ("early", "mid", "late")
        },
    }


# =============================================================================
# C3: Empirical Selective Addressability
# =============================================================================

def measure_selective_addressability(
    trace: LayerTrace,
    kv_head: int,
    *,
    alphas: Sequence[float] = (0.01, 0.05, 0.10, 0.25, 0.50, 0.90),
    gamma_ref: float = 0.20,
    history_cut: int | None = None,
    q_chunk: int = 128,
    k_chunk: int = 256,
) -> dict[str, Any]:
    """C3 / Workstream D: Empirical selective addressability R_hat_alpha and per-key max future scores.

    Evaluates:
      - Full-history prefix [0, L) queried by all causally legal queries (both historical
        and future queries across ALL GQA query heads sharing kv_head, plus per-query-head).
      - Per-key maximum future score max_{q_fut} (q^T k_j / sqrt(d)) and max |score| tails
        (explicitly separated from pooled score CDF!).
      - Selective addressability at alpha in {0.01, 0.05, 0.10, 0.25, 0.50, 0.90}.
      - Addressability INSIDE a candidate background partition (excluding 4 sinks + top 10%
        historically attended tokens), testing whether outlier removal lowers R_hat_alpha.
      - Jointly relevant token count vs individually addressable count R_hat_alpha.
      - Implied Theorem 1 separable rank lower bounds (linear spectral & quadratic bounds).
    """
    N = trace.seq_len
    L = history_cut if history_cut is not None else int(0.75 * N)
    q_heads = trace.q_heads_for_kv(kv_head)
    K_hist = trace.k_post[kv_head, :L].astype(np.float64)  # [L, d]

    max_p_all = np.zeros(L, dtype=np.float64)      # max over all legal t >= j and all GQA heads
    max_p_hist = np.zeros(L, dtype=np.float64)     # max over legal historical t in [j, L)
    max_p_future = np.zeros(L, dtype=np.float64)   # max over future t in [L, N)
    max_s_future = np.full(L, -np.inf, dtype=np.float64)       # per-key max signed future score
    max_abs_s_future = np.zeros(L, dtype=np.float64)           # per-key max |future score|
    per_qh_max_p_fut: dict[int, np.ndarray] = {qh: np.zeros(L, dtype=np.float64) for qh in q_heads}
    sum_p_hist = np.zeros(L, dtype=np.float64)     # cumulative historical attention (for bg partition)
    sum_p_future = np.zeros(L, dtype=np.float64)   # cumulative future attention (joint relevance)
    cnt_hist = 0
    cnt_future = 0

    use_cuda = torch.cuda.is_available() and (N >= 512)
    if use_cuda:
        device = torch.device("cuda")
        qc = max(q_chunk, 512)
        kc = max(k_chunk, 2048)
        with torch.no_grad():
            Kt = torch.from_numpy(np.ascontiguousarray(trace.k_post[kv_head, :L], dtype=np.float32)).to(device)
            t_max_p_all = torch.zeros(L, dtype=torch.float32, device=device)
            t_max_p_hist = torch.zeros(L, dtype=torch.float32, device=device)
            t_max_p_fut = torch.zeros(L, dtype=torch.float32, device=device)
            t_max_s_fut = torch.full((L,), -float("inf"), dtype=torch.float32, device=device)
            t_max_abs_s_fut = torch.zeros(L, dtype=torch.float32, device=device)
            t_sum_p_hist = torch.zeros(L, dtype=torch.float64, device=device)
            t_sum_p_fut = torch.zeros(L, dtype=torch.float64, device=device)

            for q_h in q_heads:
                Qt = torch.from_numpy(np.ascontiguousarray(trace.q_post[q_h], dtype=np.float32)).to(device)
                lse_t = torch.from_numpy(np.ascontiguousarray(trace.lse[q_h], dtype=np.float32)).to(device)
                t_qh_max_fut = torch.zeros(L, dtype=torch.float32, device=device)
                cnt_hist += L
                cnt_future += (N - L)

                for q0 in range(0, N, qc):
                    q1 = min(N, q0 + qc)
                    Q_blk = Qt[q0:q1]
                    lse_blk = lse_t[q0:q1]
                    q_pos = torch.arange(q0, q1, device=device)[:, None]
                    is_hist_row = (q_pos[:, 0] < L)
                    is_fut_row = ~is_hist_row
                    has_hist = bool(is_hist_row.any())
                    has_fut = bool(is_fut_row.any())

                    for k0 in range(0, L, kc):
                        k1 = min(L, k0 + kc)
                        if k0 >= q1:
                            continue
                        s_blk = torch.matmul(Q_blk, Kt[k0:k1].T) * trace.scaling
                        p_blk = torch.exp(s_blk - lse_blk[:, None])
                        if k1 > q0:
                            k_pos = torch.arange(k0, k1, device=device)[None, :]
                            mask = k_pos <= q_pos
                            p_blk = torch.where(mask, p_blk, torch.zeros_like(p_blk))

                        t_max_p_all[k0:k1] = torch.maximum(t_max_p_all[k0:k1], p_blk.max(dim=0).values)
                        if has_hist:
                            p_h = p_blk[is_hist_row]
                            t_max_p_hist[k0:k1] = torch.maximum(t_max_p_hist[k0:k1], p_h.max(dim=0).values)
                            t_sum_p_hist[k0:k1] += p_h.to(torch.float64).sum(dim=0)
                        if has_fut:
                            p_f = p_blk[is_fut_row]
                            s_f = s_blk[is_fut_row]
                            pf_max = p_f.max(dim=0).values
                            t_max_p_fut[k0:k1] = torch.maximum(t_max_p_fut[k0:k1], pf_max)
                            t_qh_max_fut[k0:k1] = torch.maximum(t_qh_max_fut[k0:k1], pf_max)
                            t_max_s_fut[k0:k1] = torch.maximum(t_max_s_fut[k0:k1], s_f.max(dim=0).values)
                            t_max_abs_s_fut[k0:k1] = torch.maximum(
                                t_max_abs_s_fut[k0:k1], s_f.abs().max(dim=0).values
                            )
                            t_sum_p_fut[k0:k1] += p_f.to(torch.float64).sum(dim=0)

                per_qh_max_p_fut[q_h] = t_qh_max_fut.cpu().numpy().astype(np.float64)
                del Qt, lse_t, t_qh_max_fut

            max_p_all = t_max_p_all.cpu().numpy().astype(np.float64)
            max_p_hist = t_max_p_hist.cpu().numpy().astype(np.float64)
            max_p_future = t_max_p_fut.cpu().numpy().astype(np.float64)
            max_s_future = t_max_s_fut.cpu().numpy().astype(np.float64)
            max_abs_s_future = t_max_abs_s_fut.cpu().numpy().astype(np.float64)
            sum_p_hist = t_sum_p_hist.cpu().numpy()
            sum_p_future = t_sum_p_fut.cpu().numpy()
            del Kt, t_max_p_all, t_max_p_hist, t_max_p_fut, t_max_s_fut, t_max_abs_s_fut, t_sum_p_hist, t_sum_p_fut
    else:
        for q_h in q_heads:
            Q_h = trace.q_post[q_h].astype(np.float64)
            lse_h = trace.lse[q_h]
            for q0 in range(0, N, q_chunk):
                q1 = min(N, q0 + q_chunk)
                Q_blk = Q_h[q0:q1]
                lse_blk = lse_h[q0:q1]
                q_pos = np.arange(q0, q1)[:, None]
                is_hist_row = np.arange(q0, q1) < L
                is_fut_row = ~is_hist_row
                cnt_hist += int(np.sum(is_hist_row))
                cnt_future += int(np.sum(is_fut_row))

                for k0 in range(0, L, k_chunk):
                    k1 = min(L, k0 + k_chunk)
                    k_pos = np.arange(k0, k1)[None, :]
                    mask = k_pos <= q_pos
                    if not np.any(mask):
                        continue
                    s_blk = (Q_blk @ K_hist[k0:k1].T) * trace.scaling
                    p_blk = np.where(mask, np.exp(s_blk - lse_blk[:, None]), 0.0)

                    max_p_all[k0:k1] = np.maximum(max_p_all[k0:k1], np.max(p_blk, axis=0))
                    if np.any(is_hist_row):
                        p_h = p_blk[is_hist_row]
                        max_p_hist[k0:k1] = np.maximum(max_p_hist[k0:k1], np.max(p_h, axis=0))
                        sum_p_hist[k0:k1] += np.sum(p_h, axis=0)
                    if np.any(is_fut_row):
                        p_f = p_blk[is_fut_row]
                        s_f = s_blk[is_fut_row]
                        max_p_future[k0:k1] = np.maximum(max_p_future[k0:k1], np.max(p_f, axis=0))
                        per_qh_max_p_fut[q_h][k0:k1] = np.maximum(per_qh_max_p_fut[q_h][k0:k1], np.max(p_f, axis=0))
                        max_s_future[k0:k1] = np.maximum(max_s_future[k0:k1], np.max(s_f, axis=0))
                        max_abs_s_future[k0:k1] = np.maximum(max_abs_s_future[k0:k1], np.max(np.abs(s_f), axis=0))
                        sum_p_future[k0:k1] += np.sum(p_f, axis=0)

    # Candidate background partition: exclude 4 initial sinks + top 10% historical-mass keys
    n_top_hist = max(4, int(0.10 * L))
    protected = set(range(min(4, L)))
    top_hist_idx = np.argsort(-sum_p_hist)
    for idx in top_hist_idx:
        if len(protected) >= n_top_hist + 4:
            break
        protected.add(int(idx))
    bg_indices = np.array([j for j in range(L) if j not in protected], dtype=np.int64)
    K_bg = K_hist[bg_indices]

    # Compute intra-background addressability (renormalized WITHIN the background partition!)
    # over future queries t in [L, N) across all GQA heads
    max_p_bg_renorm = np.zeros(bg_indices.size, dtype=np.float64)
    max_p_bg_global = max_p_future[bg_indices]
    if bg_indices.size > 0 and L < N:
        if use_cuda:
            device = torch.device("cuda")
            qc = max(q_chunk, 1024)
            kc = max(k_chunk, 4096)
            with torch.no_grad():
                K_bg_t = torch.from_numpy(np.ascontiguousarray(K_bg, dtype=np.float32)).to(device)
                t_max_bg = torch.zeros(bg_indices.size, dtype=torch.float32, device=device)
                n_bg = bg_indices.size
                for q_h in q_heads:
                    Q_fut_t = torch.from_numpy(
                        np.ascontiguousarray(trace.q_post[q_h, L:N], dtype=np.float32)
                    ).to(device)
                    for q0 in range(0, Q_fut_t.shape[0], qc):
                        q1 = min(Q_fut_t.shape[0], q0 + qc)
                        Q_blk = Q_fut_t[q0:q1]
                        if n_bg <= kc:
                            s_blk = torch.matmul(Q_blk, K_bg_t.T) * trace.scaling
                            s_blk = s_blk - s_blk.max(dim=1, keepdim=True).values
                            w = torch.exp(s_blk)
                            p_blk = w / w.sum(dim=1, keepdim=True).clamp_min(1e-30)
                            t_max_bg = torch.maximum(t_max_bg, p_blk.max(dim=0).values)
                        else:
                            bq = q1 - q0
                            m_bg = torch.full((bq,), -float("inf"), dtype=torch.float32, device=device)
                            l_bg = torch.zeros((bq,), dtype=torch.float32, device=device)
                            for k0 in range(0, n_bg, kc):
                                k1 = min(n_bg, k0 + kc)
                                s_blk = torch.matmul(Q_blk, K_bg_t[k0:k1].T) * trace.scaling
                                bm = s_blk.max(dim=1).values
                                nm = torch.maximum(m_bg, bm)
                                l_bg = l_bg * torch.where(
                                    torch.isfinite(m_bg), torch.exp(m_bg - nm), torch.zeros_like(m_bg)
                                ) + torch.exp(s_blk - nm[:, None]).sum(dim=1)
                                m_bg = nm
                            lse_bg = m_bg + torch.log(l_bg.clamp_min(1e-30))
                            for k0 in range(0, n_bg, kc):
                                k1 = min(n_bg, k0 + kc)
                                s_blk = torch.matmul(Q_blk, K_bg_t[k0:k1].T) * trace.scaling
                                p_blk = torch.exp(s_blk - lse_bg[:, None])
                                t_max_bg[k0:k1] = torch.maximum(t_max_bg[k0:k1], p_blk.max(dim=0).values)
                    del Q_fut_t
                max_p_bg_renorm = t_max_bg.cpu().numpy().astype(np.float64)
                del K_bg_t, t_max_bg
        else:
            for q_h in q_heads:
                Q_fut = trace.q_post[q_h, L:N].astype(np.float64)
                for q0 in range(0, Q_fut.shape[0], q_chunk):
                    q1 = min(Q_fut.shape[0], q0 + q_chunk)
                    Q_blk = Q_fut[q0:q1]
                    # Chunked logsumexp over K_bg
                    m_bg = np.full(q1 - q0, -np.inf)
                    l_bg = np.zeros(q1 - q0)
                    for k0 in range(0, bg_indices.size, k_chunk):
                        k1 = min(bg_indices.size, k0 + k_chunk)
                        s_blk = (Q_blk @ K_bg[k0:k1].T) * trace.scaling
                        bm = np.max(s_blk, axis=1)
                        nm = np.maximum(m_bg, bm)
                        l_bg = l_bg * np.where(np.isfinite(m_bg), np.exp(m_bg - nm), 0.0) + np.sum(
                            np.exp(s_blk - nm[:, None]), axis=1
                        )
                        m_bg = nm
                    lse_bg = m_bg + np.log(l_bg)
                    for k0 in range(0, bg_indices.size, k_chunk):
                        k1 = min(bg_indices.size, k0 + k_chunk)
                        s_blk = (Q_blk @ K_bg[k0:k1].T) * trace.scaling
                        p_blk = np.exp(s_blk - lse_bg[:, None])
                        max_p_bg_renorm[k0:k1] = np.maximum(max_p_bg_renorm[k0:k1], np.max(p_blk, axis=0))

    # Joint relevance: smallest subset covering 95% of average future mass on [0, L)
    mean_p_fut = sum_p_future / max(cnt_future, 1)
    tot_mean_fut = float(np.sum(mean_p_fut))
    if tot_mean_fut > 0:
        sorted_mean = np.sort(mean_p_fut)[::-1]
        csum = np.cumsum(sorted_mean) / tot_mean_fut
        joint_95_count = int(np.searchsorted(csum, 0.95) + 1)
        joint_90_count = int(np.searchsorted(csum, 0.90) + 1)
    else:
        joint_95_count, joint_90_count = 0, 0

    by_alpha = {}
    for a in alphas:
        r_all = int(np.sum(max_p_all >= a))
        r_hist = int(np.sum(max_p_hist >= a))
        r_fut = int(np.sum(max_p_future >= a))
        r_bg_global = int(np.sum(max_p_bg_global >= a))
        r_bg_renorm = int(np.sum(max_p_bg_renorm >= a))
        beta = _beta_a2(a, gamma_ref)
        rank_lb_quad = int(math.ceil(r_all * (beta ** 2)))
        rank_lb_spec = int(math.ceil(r_all * beta))
        rank_lb_dd = r_all if beta > 0.5 else rank_lb_spec
        bg_rank_lb_spec = int(math.ceil(r_bg_renorm * beta))
        by_alpha[f"{a:.2f}"] = {
            "R_all_legal": r_all,
            "R_all_frac": r_all / max(L, 1),
            "R_hist_only": r_hist,
            "R_future_only": r_fut,
            "R_future_frac": r_fut / max(L, 1),
            "R_bg_global_weight": r_bg_global,
            "R_bg_renormalized": r_bg_renorm,
            "R_bg_renorm_frac": r_bg_renorm / max(int(bg_indices.size), 1),
            "a2_beta_at_gamma": round(beta, 4),
            "a2_rank_lb_quadratic": rank_lb_quad,
            "a2_rank_lb_spectral_linear": rank_lb_spec,
            "a2_rank_lb_best": rank_lb_dd,
            "a2_bg_rank_lb_spectral": bg_rank_lb_spec,
        }

    per_q_head_summary = {}
    for qh in q_heads:
        mp_q = per_qh_max_p_fut[qh]
        per_q_head_summary[str(qh)] = {
            f"{a:.2f}": int(np.sum(mp_q >= a)) for a in alphas
        }

    safe_score_fracs = {
        f"le_{a:.1f}": float(np.mean(max_abs_s_future <= a))
        for a in (1.0, 1.5, 2.0, 3.0, 5.0)
    }

    return {
        "layer_idx": trace.layer_idx,
        "kv_head": kv_head,
        "history_len_L": L,
        "future_queries_per_head": N - L,
        "bg_partition_size": int(bg_indices.size),
        "gamma_ref": gamma_ref,
        "joint_relevance_90_count": joint_90_count,
        "joint_relevance_95_count": joint_95_count,
        "per_key_max_future_score": _quantiles(max_s_future[np.isfinite(max_s_future)]) if np.any(np.isfinite(max_s_future)) else {},
        "per_key_max_abs_future_score": _quantiles(max_abs_s_future),
        "per_key_max_abs_future_score_frac_le": safe_score_fracs,
        "per_key_max_future_prob": _quantiles(max_p_future),
        "by_alpha": by_alpha,
        "per_query_head_R_future": per_q_head_summary,
        "note": (
            "Empirical R_hat_alpha is a LOWER BOUND on R_alpha over a larger query domain Q. "
            "Per-key max future score is reported separately from pooled score CDF (which does NOT give safely compressible fraction)."
        ),
    }


# =============================================================================
# C4: Delayed Importance Experiment
# =============================================================================

def run_delayed_importance(
    trace: LayerTrace,
    kv_head: int,
    *,
    cut_frac: float = 0.65,
    protect_frac: float = 0.20,
    alpha_thresh: float = 0.10,
    q_chunk: int = 128,
    seed: int = 0,
) -> dict[str, Any]:
    """C4: Classify historical keys at boundary T_cut using causal info only, evaluate on future queries."""
    N = trace.seq_len
    T_cut = max(32, min(N - 16, int(cut_frac * N)))
    q_heads = trace.q_heads_for_kv(kv_head)
    K_hist = trace.k_post[kv_head, :T_cut].astype(np.float64)
    V_hist = trace.v[kv_head, :T_cut].astype(np.float64)
    M_val = float(np.max(np.linalg.norm(V_hist, axis=-1))) + 1e-12

    # Compute historical-only statistics over q_t (t < T_cut) and future statistics over q_t (t >= T_cut)
    # Using exact prefix-only softmax on [0, T_cut) for historical stats and future-to-prefix evaluation
    sum_p_hist = np.zeros(T_cut, dtype=np.float64)
    max_p_hist = np.zeros(T_cut, dtype=np.float64)
    max_p_fut = np.zeros(T_cut, dtype=np.float64)
    first_sel_delay = np.full(T_cut, -1, dtype=np.int64)  # first t >= T_cut with p_j(q_t) >= alpha_thresh

    Q_hist_all = [trace.q_post[q_h, :T_cut].astype(np.float64) for q_h in q_heads]
    Q_fut_list = [trace.q_post[q_h, T_cut:N].astype(np.float64) for q_h in q_heads]

    use_cuda = torch.cuda.is_available() and (N >= 512)
    if use_cuda:
        device = torch.device("cuda")
        qc = max(q_chunk, 1024)
        kc = 4096
        with torch.no_grad():
            Kt = torch.from_numpy(np.ascontiguousarray(trace.k_post[kv_head, :T_cut], dtype=np.float32)).to(device)
            t_sum_p_hist = torch.zeros(T_cut, dtype=torch.float64, device=device)
            t_max_p_hist = torch.zeros(T_cut, dtype=torch.float32, device=device)
            t_max_p_fut = torch.zeros(T_cut, dtype=torch.float32, device=device)
            t_first_delay = torch.full((T_cut,), N + 1, dtype=torch.int64, device=device)

            for q_h in q_heads:
                Qt = torch.from_numpy(np.ascontiguousarray(trace.q_post[q_h], dtype=np.float32)).to(device)
                lse_t = torch.from_numpy(np.ascontiguousarray(trace.lse[q_h], dtype=np.float32)).to(device)
                # Historical causal pass
                for q0 in range(0, T_cut, qc):
                    q1 = min(T_cut, q0 + qc)
                    q_pos = torch.arange(q0, q1, device=device)[:, None]
                    for k0 in range(0, q1, kc):
                        k1 = min(T_cut, k0 + kc)
                        s = torch.matmul(Qt[q0:q1], Kt[k0:k1].T) * trace.scaling
                        p = torch.exp(s - lse_t[q0:q1, None])
                        if k1 > q0:
                            k_pos = torch.arange(k0, k1, device=device)[None, :]
                            p = torch.where(k_pos <= q_pos, p, torch.zeros_like(p))
                        t_sum_p_hist[k0:k1] += p.to(torch.float64).sum(dim=0)
                        t_max_p_hist[k0:k1] = torch.maximum(t_max_p_hist[k0:k1], p.max(dim=0).values)

                # Future pass
                for q0 in range(T_cut, N, qc):
                    q1 = min(N, q0 + qc)
                    for k0 in range(0, T_cut, kc):
                        k1 = min(T_cut, k0 + kc)
                        s = torch.matmul(Qt[q0:q1], Kt[k0:k1].T) * trace.scaling
                        p = torch.exp(s - lse_t[q0:q1, None])
                        t_max_p_fut[k0:k1] = torch.maximum(t_max_p_fut[k0:k1], p.max(dim=0).values)
                        hits = p >= alpha_thresh
                        if bool(hits.any()):
                            any_col = hits.any(dim=0)
                            first_rel = hits.to(torch.int8).argmax(dim=0).to(torch.int64)
                            cand_delay = (q0 - T_cut) + first_rel
                            t_first_delay[k0:k1] = torch.where(
                                any_col, torch.minimum(t_first_delay[k0:k1], cand_delay), t_first_delay[k0:k1]
                            )
                del Qt, lse_t

            sum_p_hist = t_sum_p_hist.cpu().numpy()
            max_p_hist = t_max_p_hist.cpu().numpy().astype(np.float64)
            max_p_fut = t_max_p_fut.cpu().numpy().astype(np.float64)
            fd_np = t_first_delay.cpu().numpy()
            first_sel_delay = np.where(fd_np <= N, fd_np, -1)
            del Kt, t_sum_p_hist, t_max_p_hist, t_max_p_fut, t_first_delay
    else:
        for q_h in q_heads:
            Q_h = trace.q_post[q_h].astype(np.float64)
            lse_h = trace.lse[q_h]
            # Historical causal pass
            for q0 in range(0, T_cut, q_chunk):
                q1 = min(T_cut, q0 + q_chunk)
                q_pos = np.arange(q0, q1)[:, None]
                k_pos = np.arange(T_cut)[None, :]
                mask = k_pos <= q_pos
                s = (Q_h[q0:q1] @ K_hist.T) * trace.scaling
                p = np.where(mask, np.exp(s - lse_h[q0:q1, None]), 0.0)
                sum_p_hist += np.sum(p, axis=0)
                max_p_hist = np.maximum(max_p_hist, np.max(p, axis=0))

            # Future pass (evaluated against prefix [0, T_cut) inside full causal denominator lse_h[t])
            for q0 in range(T_cut, N, q_chunk):
                q1 = min(N, q0 + q_chunk)
                s = (Q_h[q0:q1] @ K_hist.T) * trace.scaling
                p = np.exp(s - lse_h[q0:q1, None])  # true causal weight on prefix token j at future step t
                max_p_fut = np.maximum(max_p_fut, np.max(p, axis=0))
                hits = p >= alpha_thresh
                if np.any(hits):
                    for j in np.where(np.any(hits, axis=0))[0]:
                        first_rel = int(np.argmax(hits[:, j]))
                        delay = (q0 + first_rel) - T_cut
                        if first_sel_delay[j] < 0 or delay < first_sel_delay[j]:
                            first_sel_delay[j] = delay

    Q_hist_mat = np.vstack(Q_hist_all)  # [g * T_cut, d]
    Q_fut_mat = np.vstack(Q_fut_list)   # [g * (N - T_cut), d]
    n_protect = max(4, min(T_cut - 4, int(protect_frac * T_cut)))

    # Fit causal query subspace / ellipsoid envelope on Q_hist_mat (NO future leakage!)
    mu_q = np.mean(Q_hist_mat, axis=0)
    Q_cent = Q_hist_mat - mu_q[None, :]
    cov_q = (Q_cent.T @ Q_cent) / max(Q_cent.shape[0] - 1, 1) + 1e-4 * np.eye(trace.head_dim)
    eigvals, eigvecs = np.linalg.eigh(cov_q)
    eigvals = np.maximum(eigvals, 1e-6)
    # 99th-percentile Mahalanobis radius on historical queries
    proj_whiten = Q_cent @ (eigvecs * (1.0 / np.sqrt(eigvals))[None, :])
    maha_r = np.linalg.norm(proj_whiten, axis=1)
    kappa_cert = float(np.quantile(maha_r, 0.99))
    Sigma_half = eigvecs * np.sqrt(eigvals)[None, :]  # Sigma^{1/2} = eigvecs @ diag(sqrt(eigvals))

    # Support-function upper score bound over Q_ell relative to sink anchor k_0
    k_anchor = K_hist[0]
    diff_k = K_hist - k_anchor[None, :]
    ell_sup_score = (diff_k @ mu_q + kappa_cert * np.linalg.norm(diff_k @ Sigma_half, axis=1)) * trace.scaling

    # Cluster-residual score certificate policy: k-means on K_hist, score each token by cluster residual radius
    n_clusters = max(4, min(16, T_cut // 16))
    km = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, n_init=3, batch_size=256)
    labels = km.fit_predict(K_hist)
    centers = km.cluster_centers_
    res_k = K_hist - centers[labels]
    # Per-token residual score radius under Q_ell + cluster center support
    res_rad = (np.abs(res_k @ mu_q) + kappa_cert * np.linalg.norm(res_k @ Sigma_half, axis=1)) * trace.scaling
    ctr_sup = ((centers[labels] - k_anchor[None, :]) @ mu_q + kappa_cert * np.linalg.norm((centers[labels] - k_anchor[None, :]) @ Sigma_half, axis=1)) * trace.scaling
    cluster_cert_score = ctr_sup + res_rad  # higher = less safe to compress -> protect!

    # Define the 6 causal admission policies + 1 retrospective oracle
    # Each returns a boolean mask `protected_mask` of length T_cut with exactly n_protect True entries.
    def top_mask(scores: np.ndarray) -> np.ndarray:
        idx = np.argpartition(scores, -n_protect)[-n_protect:]
        m = np.zeros(T_cut, dtype=bool)
        m[idx] = True
        return m

    # Token age: protect 2 sinks + most recent (n_protect - 2) tokens
    age_scores = np.arange(T_cut, dtype=np.float64)
    age_scores[: min(2, T_cut)] = T_cut + 100.0

    policies: dict[str, np.ndarray] = {
        "token_age": top_mask(age_scores),
        "hist_attn_freq": top_mask(sum_p_hist),
        "key_norm": top_mask(np.linalg.norm(K_hist, axis=1)),
        "max_hist_score": top_mask(max_p_hist),
        "query_subspace_envelope": top_mask(ell_sup_score),
        "cluster_residual_cert": top_mask(cluster_cert_score),
        "ORACLE_retrospective": top_mask(max_p_fut),
    }

    # Exact prefix states (F_true, lse_true) and per-policy eviction states on Q_fut_mat for prefix [0, T_cut)
    retro_important = max_p_fut >= alpha_thresh
    n_retro_imp = int(np.sum(retro_important))
    n_q_fut = Q_fut_mat.shape[0]
    d_v = V_hist.shape[1]

    policy_names = list(policies.keys())
    if use_cuda:
        device = torch.device("cuda")
        qc = 2048
        kc = 8192
        with torch.no_grad():
            Qt_fut = torch.from_numpy(np.ascontiguousarray(Q_fut_mat, dtype=np.float32)).to(device)
            Kt_h = torch.from_numpy(np.ascontiguousarray(trace.k_post[kv_head, :T_cut], dtype=np.float32)).to(device)
            Vt_h = torch.from_numpy(np.ascontiguousarray(trace.v[kv_head, :T_cut], dtype=np.float32)).to(device)

            F_true_t = torch.empty((n_q_fut, d_v), dtype=torch.float32, device=device)
            lse_true_t = torch.empty((n_q_fut,), dtype=torch.float64, device=device)

            prot_masks_t = {
                pname: torch.from_numpy(policies[pname]).to(device) for pname in policy_names
            }
            bg_mass_by_pol = {
                pname: torch.empty((n_q_fut,), dtype=torch.float32, device=device) for pname in policy_names
            }
            F_ev_by_pol = {
                pname: torch.empty((n_q_fut, d_v), dtype=torch.float32, device=device) for pname in policy_names
            }
            lse_ev_by_pol = {
                pname: torch.empty((n_q_fut,), dtype=torch.float64, device=device) for pname in policy_names
            }

            if T_cut <= kc:
                for q0 in range(0, n_q_fut, qc):
                    q1 = min(n_q_fut, q0 + qc)
                    S_blk = torch.matmul(Qt_fut[q0:q1], Kt_h.T) * trace.scaling
                    m_blk = S_blk.max(dim=1, keepdim=True).values
                    W_blk = torch.exp(S_blk - m_blk)
                    D_blk = W_blk.sum(dim=1)
                    lse_true_t[q0:q1] = m_blk[:, 0].to(torch.float64) + torch.log(
                        D_blk.to(torch.float64).clamp_min(1e-300)
                    )
                    F_true_t[q0:q1] = torch.matmul(W_blk, Vt_h) / D_blk.clamp_min(1e-30).unsqueeze(1)
                    P_blk = W_blk / D_blk.clamp_min(1e-30).unsqueeze(1)

                    for pname in policy_names:
                        pm = prot_masks_t[pname]
                        bg_mass_by_pol[pname][q0:q1] = 1.0 - P_blk[:, pm].sum(dim=1)
                        S_p = S_blk[:, pm]
                        mp = S_p.max(dim=1, keepdim=True).values
                        Wp = torch.exp(S_p - mp)
                        Dp = Wp.sum(dim=1)
                        lse_ev_by_pol[pname][q0:q1] = mp[:, 0].to(torch.float64) + torch.log(
                            Dp.to(torch.float64).clamp_min(1e-300)
                        )
                        F_ev_by_pol[pname][q0:q1] = torch.matmul(Wp, Vt_h[pm]) / Dp.clamp_min(1e-30).unsqueeze(1)
            else:
                # Stream over K chunks so VRAM stays bounded even at 64K-128K context
                for q0 in range(0, n_q_fut, qc):
                    q1 = min(n_q_fut, q0 + qc)
                    bq = q1 - q0
                    q_blk = Qt_fut[q0:q1]
                    m_run = torch.full((bq,), -float("inf"), dtype=torch.float32, device=device)
                    l_run = torch.zeros((bq,), dtype=torch.float32, device=device)
                    acc = torch.zeros((bq, d_v), dtype=torch.float32, device=device)
                    for k0 in range(0, T_cut, kc):
                        k1 = min(T_cut, k0 + kc)
                        sc = torch.matmul(q_blk, Kt_h[k0:k1].T) * trace.scaling
                        bm = sc.max(dim=1).values
                        nm = torch.maximum(m_run, bm)
                        ao = torch.where(torch.isfinite(m_run), torch.exp(m_run - nm), torch.zeros_like(m_run))
                        wc = torch.exp(sc - nm.unsqueeze(1))
                        l_run = l_run * ao + wc.sum(dim=1)
                        acc = acc * ao.unsqueeze(1) + torch.matmul(wc, Vt_h[k0:k1])
                        m_run = nm
                    lse_c = m_run.to(torch.float64) + torch.log(l_run.to(torch.float64).clamp_min(1e-300))
                    lse_true_t[q0:q1] = lse_c
                    F_true_t[q0:q1] = acc / l_run.clamp_min(1e-30).unsqueeze(1)
                    lse_c32 = lse_c.to(torch.float32)

                    for pname in policy_names:
                        pm = prot_masks_t[pname]
                        Kt_p = Kt_h[pm]
                        Vt_p = Vt_h[pm]
                        mp_run = torch.full((bq,), -float("inf"), dtype=torch.float32, device=device)
                        lp_run = torch.zeros((bq,), dtype=torch.float32, device=device)
                        accp = torch.zeros((bq, d_v), dtype=torch.float32, device=device)
                        prot_mass = torch.zeros((bq,), dtype=torch.float32, device=device)
                        m_p = Kt_p.shape[0]
                        for k0 in range(0, m_p, kc):
                            k1 = min(m_p, k0 + kc)
                            sc = torch.matmul(q_blk, Kt_p[k0:k1].T) * trace.scaling
                            prot_mass += torch.exp(sc - lse_c32.unsqueeze(1)).sum(dim=1)
                            bm = sc.max(dim=1).values
                            nm = torch.maximum(mp_run, bm)
                            ao = torch.where(torch.isfinite(mp_run), torch.exp(mp_run - nm), torch.zeros_like(mp_run))
                            wc = torch.exp(sc - nm.unsqueeze(1))
                            lp_run = lp_run * ao + wc.sum(dim=1)
                            accp = accp * ao.unsqueeze(1) + torch.matmul(wc, Vt_p[k0:k1])
                            mp_run = nm
                        bg_mass_by_pol[pname][q0:q1] = (1.0 - prot_mass).clamp_min(0.0)
                        lse_ev_by_pol[pname][q0:q1] = mp_run.to(torch.float64) + torch.log(
                            lp_run.to(torch.float64).clamp_min(1e-300)
                        )
                        F_ev_by_pol[pname][q0:q1] = accp / lp_run.clamp_min(1e-30).unsqueeze(1)

            F_prefix_true = F_true_t.cpu().numpy().astype(np.float64)
            lse_prefix_true = lse_true_t.cpu().numpy()
            precomputed_pol = {
                pname: (
                    bg_mass_by_pol[pname].cpu().numpy().astype(np.float64),
                    F_ev_by_pol[pname].cpu().numpy().astype(np.float64),
                    lse_ev_by_pol[pname].cpu().numpy(),
                )
                for pname in policy_names
            }
            del Qt_fut, Kt_h, Vt_h, F_true_t, lse_true_t, prot_masks_t, bg_mass_by_pol, F_ev_by_pol, lse_ev_by_pol
    else:
        S_fut_full = (Q_fut_mat @ K_hist.T) * trace.scaling  # [g*(N-T_cut), T_cut]
        m_full = np.max(S_fut_full, axis=1, keepdims=True)
        W_full = np.exp(S_fut_full - m_full)
        D_full_shifted = np.sum(W_full, axis=1)
        lse_prefix_true = m_full[:, 0] + np.log(D_full_shifted)
        F_prefix_true = (W_full @ V_hist) / D_full_shifted[:, None]
        P_full = W_full / D_full_shifted[:, None]
        precomputed_pol = None

    policy_reports = {}
    for pname, prot_mask in policies.items():
        bg_mask = ~prot_mask
        # False-safe admission: keys admitted to bg that later reach p_j(q) >= alpha_thresh
        false_safe = bg_mask & retro_important
        n_bg = int(np.sum(bg_mask))
        n_fs = int(np.sum(false_safe))
        recall = float(np.sum(prot_mask & retro_important)) / max(n_retro_imp, 1) if n_retro_imp > 0 else 1.0

        fs_delays = first_sel_delay[false_safe]
        fs_delays = fs_delays[fs_delays >= 0]

        if precomputed_pol is not None:
            bg_future_mass, F_evict, lse_evict = precomputed_pol[pname]
        else:
            bg_future_mass = np.sum(P_full[:, bg_mask], axis=1)
            S_prot = S_fut_full[:, prot_mask]
            mp = np.max(S_prot, axis=1, keepdims=True)
            Wp = np.exp(S_prot - mp)
            Dp_s = np.sum(Wp, axis=1)
            lse_evict = mp[:, 0] + np.log(Dp_s)
            F_evict = (Wp @ V_hist[prot_mask]) / Dp_s[:, None]

        out_err = np.linalg.norm(F_prefix_true - F_evict, axis=1)
        lse_err = np.abs(lse_prefix_true - lse_evict)
        dapp_err = exact_append_distance_batch(F_prefix_true, lse_prefix_true, F_evict, lse_evict, M_val)

        policy_reports[pname] = {
            "is_oracle": pname.startswith("ORACLE"),
            "n_protected": int(np.sum(prot_mask)),
            "n_admitted_bg": n_bg,
            "n_false_safe_bg": n_fs,
            "false_safe_rate": n_fs / max(n_bg, 1),
            "recall_retro_important": recall,
            "delay_to_first_retrieval_p50": float(np.median(fs_delays)) if fs_delays.size else float("nan"),
            "delay_to_first_retrieval_p90": float(np.quantile(fs_delays, 0.90)) if fs_delays.size else float("nan"),
            "future_bg_mass_mean": float(np.mean(bg_future_mass)),
            "future_bg_mass_p95": float(np.quantile(bg_future_mass, 0.95)),
            "future_bg_mass_max": float(np.max(bg_future_mass)),
            "evict_output_err_mean": float(np.mean(out_err)),
            "evict_output_err_p95": float(np.quantile(out_err, 0.95)),
            "evict_lse_err_mean": float(np.mean(lse_err)),
            "evict_lse_err_p95": float(np.quantile(lse_err, 0.95)),
            "evict_dapp_mean": float(np.mean(dapp_err)),
            "evict_dapp_p95": float(np.quantile(dapp_err, 0.95)),
            "evict_dapp_normalized_p95": float(np.quantile(dapp_err, 0.95)) / M_val,
        }

    return {
        "layer_idx": trace.layer_idx,
        "kv_head": kv_head,
        "T_cut": T_cut,
        "future_len": N - T_cut,
        "protect_frac": protect_frac,
        "alpha_thresh": alpha_thresh,
        "n_retro_important_tokens": n_retro_imp,
        "M_value_norm_max": M_val,
        "kappa_cert_p99": kappa_cert,
        "policies": policy_reports,
    }


# =============================================================================
# C5: Joint Query-Key Feature Complexity
# =============================================================================

def measure_feature_complexity(
    trace: LayerTrace,
    kv_head: int,
    *,
    cut_frac: float = 0.65,
    ranks: Sequence[int] = (4, 8, 16, 32),
    n_clusters: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    """C5: Measure SVD, numerical/stable/effective rank, and held-out approximation of A and W=exp(A).

    Splits strictly chronologically (fit on historical Q_hist, evaluate on held-out Q_fut) —
    never randomly splitting rows from the same sequence.
    """
    N = trace.seq_len
    T_cut = max(32, min(N - 16, int(cut_frac * N)))
    q_heads = trace.q_heads_for_kv(kv_head)
    d = trace.head_dim

    K_hist = trace.k_post[kv_head, :T_cut].astype(np.float64)
    Q_hist = np.vstack([trace.q_post[qh, :T_cut].astype(np.float64) for qh in q_heads])
    Q_fut = np.vstack([trace.q_post[qh, T_cut:N].astype(np.float64) for qh in q_heads])

    # Cap row counts for SVD speed if huge (stratified chronological slices)
    if Q_fut.shape[0] > 512:
        idx_f = np.linspace(0, Q_fut.shape[0] - 1, 512, dtype=int)
        Q_fut_eval = Q_fut[idx_f]
    else:
        Q_fut_eval = Q_fut
    if Q_hist.shape[0] > 512:
        idx_h = np.linspace(0, Q_hist.shape[0] - 1, 512, dtype=int)
        Q_hist_fit = Q_hist[idx_h]
    else:
        Q_hist_fit = Q_hist

    A_fut = (Q_fut_eval @ K_hist.T) * trace.scaling  # [n_qf, T_cut]
    # Gauge-stabilized exponential matrix W_stab = exp(A - row_max(A)) (same rank and relative error as exp(A)!)
    A_rowmax = np.max(A_fut, axis=1, keepdims=True)
    W_stab = np.exp(A_fut - A_rowmax)

    def spectral_stats(mat: np.ndarray) -> dict[str, Any]:
        s = np.linalg.svd(mat, compute_uv=False)
        s = s[s > 0]
        if s.size == 0:
            return {"stable_rank": 0.0, "effective_rank": 0.0, "num_rank_1e2": 0, "num_rank_1e3": 0, "svd_energy_95": 0, "svd_energy_99": 0}
        s_norm = s / s[0]
        p = s / np.sum(s)
        eff_rank = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-300)))))
        stable_rank = float(np.sum(s * s) / (s[0] * s[0]))
        cum_e = np.cumsum(s * s) / float(np.sum(s * s))
        return {
            "sigma_1": float(s[0]),
            "stable_rank": stable_rank,
            "effective_rank": eff_rank,
            "svd_energy_95": int(np.searchsorted(cum_e, 0.95) + 1),
            "svd_energy_99": int(np.searchsorted(cum_e, 0.99) + 1),
            "num_rank_1e1": int(np.sum(s_norm >= 1e-1)),
            "num_rank_1e2": int(np.sum(s_norm >= 1e-2)),
            "num_rank_1e3": int(np.sum(s_norm >= 1e-3)),
            "top8_sv_ratios": [round(float(x), 5) for x in s_norm[:8]],
        }

    stats_K = spectral_stats(K_hist)
    stats_Q = spectral_stats(Q_fut_eval)
    stats_A = spectral_stats(A_fut)
    stats_W = spectral_stats(W_stab)

    # Compare 4 projection/approximation methods on held-out A_fut (accounting for projection bytes!)
    # 1. Ordinary key PCA (fit on K_hist)
    k_mean = np.mean(K_hist, axis=0)
    _, _, Vt_k = np.linalg.svd(K_hist - k_mean, full_matrices=False)
    # 2. Joint Q-K projection (fit on Q_hist_fit @ K_hist^T via right singular vectors of weighted K)
    # Specifically, project K onto top-r subspace of Q_hist covariance: Sigma_Q^{1/2} K
    q_mean = np.mean(Q_hist_fit, axis=0)
    Qc = Q_hist_fit - q_mean
    # Joint left/right factors of A_hist_centered = Qc @ (K_hist - k_mean)^T
    A_hist_c = (Qc @ (K_hist - k_mean).T) * trace.scaling
    _, _, Vt_joint = np.linalg.svd(A_hist_c, full_matrices=False)
    # Map back to key space via ridge projection or direct SVD of Qc^T Qc weighted K:
    # Exact optimal rank-r key subspace minimizing ||Qc (K - K P_U)||_F^2 is top-r eigenvectors of (K_c^T K_c) in Qc metric!
    # Compute SVD of (Qc @ K_c^T): equivalently K_weighted = R_q @ K_c^T where R_q is QR factor of Qc!
    _, R_q = np.linalg.qr(Qc, mode="reduced")  # [min(n,d), d]
    # Top-r right singular vectors of R_q @ K_c^T in R^d:
    U_rq, _, _ = np.linalg.svd(R_q @ (K_hist - k_mean).T, full_matrices=False)
    # Better: orthogonal subspace in Q-space! If we project (q - q_mean) onto top-r SVD of Qc @ K_c^T:
    # A_hat = (q_mean @ K^T) + ((q - q_mean) U_r) (K_c U_r)^T  with U_r = top-r right singular vectors of Qc (query PCA)
    _, _, Vt_q = np.linalg.svd(Qc, full_matrices=False)

    # 3. Cluster-local PCA
    n_cl = max(2, min(n_clusters, T_cut // 8))
    km = MiniBatchKMeans(n_clusters=n_cl, random_state=seed, n_init=3, batch_size=256)
    cl_labels = km.fit_predict(K_hist)
    cl_centers = km.cluster_centers_

    # Evaluate each rank r (storage measured in fp16 bytes: 2 bytes per float)
    full_k_bytes = T_cut * d * 2
    method_comparisons = {}
    for r in ranks:
        if r >= d:
            continue
        # Key PCA: store mean (d) + U_r (d*r) + coords (T_cut*r)
        U_k = Vt_k[:r].T  # [d, r]
        K_hat_kpca = k_mean[None, :] + ((K_hist - k_mean) @ U_k) @ U_k.T
        A_hat_kpca = (Q_fut_eval @ K_hat_kpca.T) * trace.scaling
        err_kpca = np.abs(A_fut - A_hat_kpca)
        # Relative kernel error exp(|delta|) - 1 bounded / exact |exp(A_hat)-exp(A)|/exp(A) = |exp(A_hat-A)-1|
        rel_W_kpca = np.abs(np.exp(np.clip(A_hat_kpca - A_fut, -50, 50)) - 1.0)
        bytes_kpca = (d + d * r + T_cut * r) * 2

        # Joint Q-subspace projection: store q_mean (d), U_q (d*r), static bias (q_mean @ K_hist^T) (T_cut), coords (T_cut*r)
        U_q = Vt_q[:r].T
        bias_q = (K_hist @ q_mean) * trace.scaling
        A_hat_jq = bias_q[None, :] + ((Q_fut_eval - q_mean) @ U_q) @ (K_hist @ U_q).T * trace.scaling
        err_jq = np.abs(A_fut - A_hat_jq)
        rel_W_jq = np.abs(np.exp(np.clip(A_hat_jq - A_fut, -50, 50)) - 1.0)
        bytes_jq = (d + d * r + T_cut + T_cut * r) * 2

        # Cluster-local PCA: divide rank budget across clusters or use shared local dim r_loc = max(1, r // 2)
        r_loc = max(1, r // 2)
        K_hat_cl = np.zeros_like(K_hist)
        cl_dict_floats = n_cl * d  # centers
        cl_coord_floats = 0
        for c in range(n_cl):
            idx_c = np.where(cl_labels == c)[0]
            if idx_c.size == 0:
                continue
            res_c = K_hist[idx_c] - cl_centers[c]
            rc = min(r_loc, idx_c.size, d)
            _, _, Vtc = np.linalg.svd(res_c, full_matrices=False)
            Uc = Vtc[:rc].T
            K_hat_cl[idx_c] = cl_centers[c] + (res_c @ Uc) @ Uc.T
            cl_dict_floats += d * rc
            cl_coord_floats += idx_c.size * rc
        A_hat_cl = (Q_fut_eval @ K_hat_cl.T) * trace.scaling
        err_cl = np.abs(A_fut - A_hat_cl)
        rel_W_cl = np.abs(np.exp(np.clip(A_hat_cl - A_fut, -50, 50)) - 1.0)
        bytes_cl = (cl_dict_floats + cl_coord_floats) * 2

        method_comparisons[f"r={r}"] = {
            "key_pca": {
                "score_err_max": float(np.max(err_kpca)),
                "score_err_p99": float(np.quantile(err_kpca, 0.99)),
                "rel_kernel_err_p99": float(np.quantile(rel_W_kpca, 0.99)),
                "rel_kernel_err_max": float(np.max(rel_W_kpca)),
                "storage_bytes_fp16": int(bytes_kpca),
                "vs_full_keys_ratio": round(bytes_kpca / full_k_bytes, 4),
            },
            "joint_q_proj": {
                "score_err_max": float(np.max(err_jq)),
                "score_err_p99": float(np.quantile(err_jq, 0.99)),
                "rel_kernel_err_p99": float(np.quantile(rel_W_jq, 0.99)),
                "rel_kernel_err_max": float(np.max(rel_W_jq)),
                "storage_bytes_fp16": int(bytes_jq),
                "vs_full_keys_ratio": round(bytes_jq / full_k_bytes, 4),
            },
            "cluster_local_pca": {
                "r_local": r_loc,
                "n_clusters": n_cl,
                "score_err_max": float(np.max(err_cl)),
                "score_err_p99": float(np.quantile(err_cl, 0.99)),
                "rel_kernel_err_p99": float(np.quantile(rel_W_cl, 0.99)),
                "rel_kernel_err_max": float(np.max(rel_W_cl)),
                "storage_bytes_fp16": int(bytes_cl),
                "vs_full_keys_ratio": round(bytes_cl / full_k_bytes, 4),
            },
        }

    # 4. Centered residual polynomial kernel (degree 0, 1, 2) inside clusters on held-out Q_fut_eval
    poly_eval = {}
    for deg in (0, 1, 2):
        W_hat_poly = np.zeros_like(W_stab)
        for c in range(n_cl):
            idx_c = np.where(cl_labels == c)[0]
            if idx_c.size == 0:
                continue
            res_c = K_hist[idx_c] - cl_centers[c]
            # Exact gauge factor exp(q^T c_b - row_max)
            s_ctr = (Q_fut_eval @ cl_centers[c]) * trace.scaling  # [n_qf]
            s_res = (Q_fut_eval @ res_c.T) * trace.scaling        # [n_qf, |C_c|]
            # Taylor approximation of exp(s_res)
            t_approx = np.ones_like(s_res)
            if deg >= 1:
                t_approx = t_approx + s_res
            if deg >= 2:
                t_approx = t_approx + 0.5 * (s_res ** 2)
            W_hat_poly[:, idx_c] = np.exp(s_ctr[:, None] - A_rowmax) * t_approx
        rel_poly = np.abs(W_hat_poly - W_stab) / np.maximum(W_stab, 1e-300)
        neg_frac = float(np.mean(W_hat_poly <= 0.0))
        poly_eval[f"deg={deg}"] = {
            "rel_kernel_err_p50": float(np.quantile(rel_poly, 0.50)),
            "rel_kernel_err_p95": float(np.quantile(rel_poly, 0.95)),
            "rel_kernel_err_p99": float(np.quantile(rel_poly, 0.99)),
            "rel_kernel_err_max": float(np.max(rel_poly)),
            "nonpositive_entry_frac": neg_frac,
        }

    return {
        "layer_idx": trace.layer_idx,
        "kv_head": kv_head,
        "T_cut": T_cut,
        "n_fut_eval_queries": int(Q_fut_eval.shape[0]),
        "K_spectral": stats_K,
        "Q_spectral": stats_Q,
        "A_spectral": stats_A,
        "W_gauge_stabilized_spectral": stats_W,
        "projection_methods": method_comparisons,
        "centered_cluster_poly_empirical": poly_eval,
        "note": (
            "Finite-sample held-out matrix ranks are empirical; 99% SVD Frobenius energy "
            "does NOT imply uniform relative exponential-kernel approximation."
        ),
    }


# =============================================================================
# C6: Cluster-Local Feature Economics
# =============================================================================

def _min_taylor_degree(rho: float, gamma_target: float, max_deg: int = 30) -> int:
    """Least polynomial degree p >= 0 with tightened Theorem B3 bound e^rho * rho^(p+1)/(p+1)! <= gamma_target."""
    if rho <= 1e-12:
        return 0
    for p in range(0, max_deg + 1):
        # Compute in log-space to avoid overflow
        log_err = rho + (p + 1) * math.log(rho) - math.lgamma(p + 2)
        if log_err <= math.log(gamma_target):
            return p
    return max_deg + 1


def measure_cluster_economics(
    trace: LayerTrace,
    kv_head: int,
    *,
    cut_frac: float = 0.75,
    protect_frac: float = 0.15,
    cluster_counts: Sequence[int] = (1, 4, 16, 64),
    gamma_target: float = 0.20,
    bytes_per_float_kv: int = 2,      # fp16/bf16 KV cache
    bytes_per_float_moment: int = 4,  # fp32 moment accumulators for numerical stability
    seed: int = 0,
) -> dict[str, Any]:
    """C6: Full byte-level economic audit of centered cluster-local polynomial features vs KV cache."""
    N = trace.seq_len
    T_cut = max(32, min(N - 8, int(cut_frac * N)))
    q_heads = trace.q_heads_for_kv(kv_head)
    d_k = trace.head_dim
    d_v = trace.v.shape[-1]

    K_hist = trace.k_post[kv_head, :T_cut].astype(np.float64)
    Q_hist = np.vstack([trace.q_post[qh, :T_cut].astype(np.float64) for qh in q_heads])
    Q_fut = np.vstack([trace.q_post[qh, T_cut:N].astype(np.float64) for qh in q_heads])

    # Identify protected exact tokens (4 sinks + top historical attention) and background partition
    # Quick causal historical importance on sampled historical queries
    idx_q = np.linspace(0, Q_hist.shape[0] - 1, min(256, Q_hist.shape[0]), dtype=int)
    S_sample = (Q_hist[idx_q] @ K_hist.T) * trace.scaling
    S_sample -= np.max(S_sample, axis=1, keepdims=True)
    W_sample = np.exp(S_sample)
    W_sample /= np.sum(W_sample, axis=1, keepdims=True)
    imp = np.mean(W_sample, axis=0)
    imp[: min(4, T_cut)] += 10.0

    n_prot = max(4, int(protect_frac * T_cut))
    prot_idx = np.argpartition(imp, -n_prot)[-n_prot:]
    prot_mask = np.zeros(T_cut, dtype=bool)
    prot_mask[prot_idx] = True
    bg_mask = ~prot_mask
    K_bg = K_hist[bg_mask]
    n_bg = int(K_bg.shape[0])

    # Fit query ellipsoid Q_cert on Q_hist (and measure empirical residual scores on held-out Q_fut!)
    mu_q = np.mean(Q_hist, axis=0)
    Qc = Q_hist - mu_q[None, :]
    cov_q = (Qc.T @ Qc) / max(Qc.shape[0] - 1, 1) + 1e-4 * np.eye(d_k)
    ev, U = np.linalg.eigh(cov_q)
    ev = np.maximum(ev, 1e-6)
    Sigma_half = U * np.sqrt(ev)[None, :]
    maha = np.linalg.norm(Qc @ (U * (1.0 / np.sqrt(ev))[None, :]), axis=1)
    kappa_p99 = float(np.quantile(maha, 0.99))

    # Original KV cache bytes (fp16) for T_cut tokens and for the n_bg replaced background tokens
    full_kv_bytes = T_cut * (d_k + d_v) * bytes_per_float_kv
    bg_kv_bytes = n_bg * (d_k + d_v) * bytes_per_float_kv
    exact_tier_bytes = n_prot * (d_k + d_v) * bytes_per_float_kv

    # Effective residual subspace dimension s_eff (capturing 95% of residual score energy)
    Q_fut_c = Q_fut - mu_q[None, :]

    configs = []
    for B in cluster_counts:
        if B > n_bg:
            continue
        if B == 1:
            labels = np.zeros(n_bg, dtype=np.int64)
            centers = np.mean(K_bg, axis=0, keepdims=True)
        else:
            km = MiniBatchKMeans(n_clusters=B, random_state=seed, n_init=3, batch_size=256)
            labels = km.fit_predict(K_bg)
            centers = km.cluster_centers_

        # Per-cluster certified residual score radius rho_b (with mu_q absorbed into positive weights!)
        # AND empirical held-out residual score radius on Q_fut_c
        rho_cert_list = []
        rho_emp_list = []
        sub_dim_list = []
        for b in range(B):
            idx_b = np.where(labels == b)[0]
            if idx_b.size == 0:
                continue
            res_b = K_bg[idx_b] - centers[b]
            # Certified ellipsoid radius: max_{j in C_b} kappa_p99 * ||Sigma^{1/2} r_j||_2 * scaling
            r_cert = float(np.max(kappa_p99 * np.linalg.norm(res_b @ Sigma_half, axis=1) * trace.scaling))
            # Empirical held-out radius on Q_fut_c: max_{q in Q_fut, j in C_b} |(q - mu_q)^T r_j| * scaling
            r_emp = float(np.max(np.abs(Q_fut_c @ res_b.T) * trace.scaling))
            rho_cert_list.append(r_cert)
            rho_emp_list.append(r_emp)
            # Effective residual SVD dim capturing 95% variance inside cluster
            if idx_b.size >= 2:
                sv = np.linalg.svd(res_b, compute_uv=False)
                cum = np.cumsum(sv * sv) / max(float(np.sum(sv * sv)), 1e-30)
                sub_dim_list.append(int(np.searchsorted(cum, 0.95) + 1))
            else:
                sub_dim_list.append(1)

        rho_cert_arr = np.array(rho_cert_list)
        rho_emp_arr = np.array(rho_emp_list)
        rho_cert_p50 = float(np.median(rho_cert_arr))
        rho_cert_p90 = float(np.quantile(rho_cert_arr, 0.90))
        rho_cert_max = float(np.max(rho_cert_arr))
        rho_emp_p90 = float(np.quantile(rho_emp_arr, 0.90))
        rho_emp_max = float(np.max(rho_emp_arr))

        deg_cert_p50 = _min_taylor_degree(rho_cert_p50, gamma_target)
        deg_cert_p90 = _min_taylor_degree(rho_cert_p90, gamma_target)
        deg_emp_p90 = _min_taylor_degree(rho_emp_p90, gamma_target)

        # Compute exact byte cost for:
        #   (a) Full-dim centered Taylor at deg = deg_emp_p90 (and at fixed deg=0, deg=1, deg=2)
        #   (b) Projected-subspace centered Taylor (s = median intrinsic dim, capped at 16)
        #   (c) Weighted atomic episodic alternative (1 centroid atom per cluster = B atoms!)
        def poly_bytes(dim: int, deg: int, include_proj: bool) -> dict[str, Any]:
            if deg > 6:
                feat_mult = -1  # combinatorial explosion
                moment_bytes = -1
                viable = False
            else:
                feat_mult = math.comb(dim + deg, deg)
                # Per cluster: center c_b (d_k, fp16) + routing/radius metadata (16 bytes)
                # + optional projection U_b (d_k * dim, fp16) + moments (feat_mult * (d_v + 1), fp32)
                ctr_bytes = B * (d_k * bytes_per_float_kv + 16)
                proj_bytes = (B * d_k * dim * bytes_per_float_kv) if include_proj else 0
                moment_bytes = B * feat_mult * (d_v + 1) * bytes_per_float_moment
                total_bg_feat_bytes = ctr_bytes + proj_bytes + moment_bytes
                viable = total_bg_feat_bytes < bg_kv_bytes
                return {
                    "dim": dim,
                    "degree": deg,
                    "feature_multiplicity_per_cluster": feat_mult,
                    "center_and_meta_bytes": int(ctr_bytes),
                    "proj_bytes": int(proj_bytes),
                    "moment_bytes": int(moment_bytes),
                    "bg_feature_bytes": int(total_bg_feat_bytes),
                    "total_hybrid_bytes": int(exact_tier_bytes + total_bg_feat_bytes),
                    "bg_vs_replaced_kv_ratio": round(total_bg_feat_bytes / max(bg_kv_bytes, 1), 4),
                    "total_vs_full_kv_ratio": round((exact_tier_bytes + total_bg_feat_bytes) / max(full_kv_bytes, 1), 4),
                    "viable_smaller_than_replaced_kv": bool(viable),
                }
            return {
                "dim": dim,
                "degree": deg,
                "feature_multiplicity_per_cluster": -1,
                "bg_feature_bytes": -1,
                "bg_vs_replaced_kv_ratio": float("inf"),
                "viable_smaller_than_replaced_kv": False,
            }

        # Weighted atomic episodic alternative: B weighted centroid atoms (k_b, v_b, log_w_b)
        atomic_bg_bytes = B * ((d_k + d_v) * bytes_per_float_kv + 4)

        configs.append({
            "n_clusters": B,
            "mean_cluster_size": round(n_bg / max(B, 1), 2),
            "rho_cert_p50": round(rho_cert_p50, 4),
            "rho_cert_p90": round(rho_cert_p90, 4),
            "rho_cert_max": round(rho_cert_max, 4),
            "rho_emp_p90": round(rho_emp_p90, 4),
            "rho_emp_max": round(rho_emp_max, 4),
            "req_deg_cert_p50": deg_cert_p50,
            "req_deg_cert_p90": deg_cert_p90,
            "req_deg_emp_p90": deg_emp_p90,
            "median_cluster_95pct_subspace_dim": int(np.median(sub_dim_list)) if sub_dim_list else d_k,
            "full_dim_deg0_centroid": poly_bytes(d_k, 0, False),
            "full_dim_deg1_linear": poly_bytes(d_k, 1, False),
            "full_dim_deg2_quadratic": poly_bytes(d_k, 2, False),
            "full_dim_at_emp_p90_deg": poly_bytes(d_k, deg_emp_p90, False),
            "full_dim_at_cert_p90_deg": poly_bytes(d_k, deg_cert_p90, False),
            "weighted_atomic_episodic": {
                "bg_bytes": int(atomic_bg_bytes),
                "total_hybrid_bytes": int(exact_tier_bytes + atomic_bg_bytes),
                "bg_vs_replaced_kv_ratio": round(atomic_bg_bytes / max(bg_kv_bytes, 1), 4),
                "total_vs_full_kv_ratio": round((exact_tier_bytes + atomic_bg_bytes) / max(full_kv_bytes, 1), 4),
                "viable_smaller_than_replaced_kv": bool(atomic_bg_bytes < bg_kv_bytes),
            },
        })

    return {
        "layer_idx": trace.layer_idx,
        "kv_head": kv_head,
        "T_cut": T_cut,
        "n_protected": n_prot,
        "n_background": n_bg,
        "head_dim": d_k,
        "gamma_target": gamma_target,
        "full_kv_bytes_fp16": int(full_kv_bytes),
        "bg_replaced_kv_bytes_fp16": int(bg_kv_bytes),
        "exact_tier_bytes_fp16": int(exact_tier_bytes),
        "cluster_configs": configs,
    }
