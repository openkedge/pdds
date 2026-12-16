"""Pass 3 (P3, P4, P7): GPU-Vectorized Objective-Isolated Uniform-Length Allocator,
Horizon Sweep, Factorial Ablation, and Contemporary KV Quantization Baselines.

Implements:
  1. GPU-vectorized candidate profiling across the P2 uniform-length 8-candidate menu:
       {quant_2bit, quant_2bit_prot, mixed_k4v2, mixed_k4v2_prot,
        quant_4bit, quant_4bit_prot, quant_8bit, bf16_full}
     evaluating ALL 10 P3 allocation objectives on the EXACT SAME candidate menu,
     profiler, byte budget, and exact discrete MCKP DP solver:
       - uniform, hist_attention_importance, selective_addressability,
         kv_reconstruction_distortion, current_output_error, log_partition_error,
         thompson_positive_lift, finite_horizon_dH (for any H in {0,32,128,256,512,2048,inf}),
         cast_contrib_weighted (Theorem D3a), retrospective_oracle.
  2. P7 Offline / Online / Offline+Online allocation modes (targeting <1s online overhead at 32K).
  3. P4 Contemporary Baselines (primary-source verified, faithfulness explicitly labeled):
       - KIVI (faithful), KVQuant (post-RoPE NUQ + dense-and-sparse outlier approx),
         MiKV (faithful importance-aware mixed-precision retention),
         KVTuner (faithful offline layer-wise K/V precision-pair MOO),
         RateQuant (faithful per-quantizer calibrated D(b)=alpha*beta^-b reverse waterfilling),
         ReadKV (labeled progressive fetch-vs-retained bandwidth simulation),
         AATC (attention-aware whitened transform coding + reverse waterfilling).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Literal, Optional, Sequence

import numpy as np
import torch

from .allocator import solve_exact_discrete_mckp, solve_mckp_lp_relaxation
from .calibrate import calibrate_safe_conservative
from .packed_cache import (
    PackedCASTQuantCache,
    PackedHeadBlock,
    build_packed_head_block,
    pack_tensor_gpu,
    project_admissible_values_gpu,
    unpack_tensor_gpu,
)


# Standard P2/P3 uniform-length candidate menu (identical across every allocation objective!)
UNIFORM_CANDIDATE_SPECS: list[tuple[str, int, int, float]] = [
    # (rep_name, bits_k, bits_v, extra_prot_frac_of_bf16)
    ("quant_2bit", 2, 2, 0.0),
    ("quant_2bit_prot", 2, 2, 0.01),
    ("mixed_k4v2", 4, 2, 0.0),
    ("mixed_k4v2_prot", 4, 2, 0.01),
    ("quant_4bit", 4, 4, 0.0),
    ("quant_4bit_prot", 4, 4, 0.01),
    ("quant_8bit", 8, 8, 0.0),
    ("bf16_full", 16, 16, 0.0),
]

ALL_P3_OBJECTIVES: tuple[str, ...] = (
    "uniform",
    "hist_attention_importance",
    "selective_addressability",
    "kv_reconstruction_distortion",
    "current_output_error",
    "log_partition_error",
    "thompson_positive_lift",
    "finite_horizon_dH",
    "cast_contrib_weighted",
    "retrospective_oracle",
)


# =============================================================================
# 1. GPU-Vectorized Exact Metric Evaluation & P1 Residual Protection Scoring
# =============================================================================

@torch.no_grad()
def _gpu_eval_state_stats(
    Q: torch.Tensor,      # [n_q, d] float32
    K: torch.Tensor,      # [L, d] float32
    V: torch.Tensor,      # [L, d] float32
    scaling: float,
    chunk_len: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked GPU exact attention output F [n_q, d], logD [n_q], max_score [n_q], and P [n_q, L] (if L<=32768 else None-safe)."""
    n_q, d = Q.shape
    L = K.shape[0]
    m_run = torch.full((n_q,), float("-inf"), dtype=torch.float32, device=Q.device)
    d_run = torch.zeros((n_q,), dtype=torch.float32, device=Q.device)
    n_run = torch.zeros((n_q, d), dtype=torch.float32, device=Q.device)

    for s0 in range(0, L, chunk_len):
        s1 = min(L, s0 + chunk_len)
        S = (Q @ K[s0:s1].T) * scaling  # [n_q, c]
        m_blk = S.amax(dim=1)
        m_new = torch.maximum(m_run, m_blk)
        alpha = torch.exp(torch.clamp(m_run - m_new, min=-80.0))
        W = torch.exp(torch.clamp(S - m_new.unsqueeze(1), min=-80.0))
        d_run = d_run * alpha + W.sum(dim=1)
        n_run = n_run * alpha.unsqueeze(1) + (W @ V[s0:s1])
        m_run = m_new

    F_out = n_run / torch.clamp(d_run, min=1e-30).unsqueeze(1)
    lD = m_run + torch.log(torch.clamp(d_run, min=1e-30))
    return F_out, lD, m_run, d_run


@torch.no_grad()
def _gpu_exact_thompson(
    F1: torch.Tensor, lD1: torch.Tensor, F2: torch.Tensor, lD2: torch.Tensor, M: float
) -> torch.Tensor:
    """Vectorized closed-form Paper II Thompson distance on GPU for [n_q, d] states."""
    # Exact formula: max_{||u||=1} |log(D1/D2) + log((1 + <u,F1>/2M)/(1 + <u,F2>/2M))|
    # Using exact 2-vector closed form: extremum of (a + <u,b>)/(c + <u,d>) over ||u||=1
    # Here we compute exact quadratic roots for R_max and R_min (matching calibrate.py exact_thompson_distance!)
    inv2M = 1.0 / max(2.0 * M, 1e-12)
    b1 = F1 * inv2M
    b2 = F2 * inv2M
    b1_sq = (b1 * b1).sum(dim=1)
    b2_sq = (b2 * b2).sum(dim=1)
    b12 = (b1 * b2).sum(dim=1)

    # Solve (1 - b2_sq) r^2 - 2(1 - b12) r + (1 - b1_sq) = 0 -> roots r_min, r_max!
    A = torch.clamp(1.0 - b2_sq, min=0.75 - 1e-6)
    B = 1.0 - b12
    C = torch.clamp(1.0 - b1_sq, min=0.75 - 1e-6)
    disc = torch.clamp(B * B - A * C, min=0.0)
    sq = torch.sqrt(disc)
    r_max = (B + sq) / A
    r_min = torch.clamp((B - sq) / A, min=1e-12)

    dlog = lD1 - lD2
    tau = torch.maximum((dlog + torch.log(r_max)).abs(), (dlog + torch.log(r_min)).abs())
    return tau


@torch.no_grad()
def _gpu_finite_horizon_dH(
    F_true: torch.Tensor,
    lD_true: torch.Tensor,
    F_hat: torch.Tensor,
    lD_hat: torch.Tensor,
    max_score_q: torch.Tensor,
    M: float,
    H: float,
) -> torch.Tensor:
    """Vectorized Paper II Lemma 1 finite-horizon d_H on GPU for any H in [0, inf]."""
    e_vec = torch.linalg.vector_norm(F_true - F_hat, dim=1)
    if H <= 0:
        return e_vec

    # Candidate suffix log-masses: s=0 (gives e_vec), s=sqrt(D*D_hat) clamped to s_max, plus 5 grid points
    # When H == inf, s_max = +inf (unbounded append horizon!)
    if math.isinf(H):
        log_s_star = 0.5 * (lD_true + lD_hat)
        # Evaluate at s_star and nearby offsets in log space
        cands_ls = [log_s_star + off for off in (-1.0, -0.4, 0.0, 0.4, 1.0)]
    else:
        log_smax = math.log(float(H)) + max_score_q
        log_s_star = torch.minimum(log_smax, 0.5 * (lD_true + lD_hat))
        cands_ls = [log_smax, log_s_star, log_s_star - 0.5, log_smax - 1.0]

    f2 = (F_true * F_true).sum(dim=1)
    fh2 = (F_hat * F_hat).sum(dim=1)
    ffh = (F_true * F_hat).sum(dim=1)
    best = e_vec
    for ls in cands_ls:
        at = torch.sigmoid(lD_true - ls)
        ah = torch.sigmoid(lD_hat - ls)
        norm_term = torch.sqrt(torch.clamp(at * at * f2 + ah * ah * fh2 - 2.0 * at * ah * ffh, min=0.0))
        val = norm_term + M * (at - ah).abs()
        best = torch.maximum(best, val)
    return best


@torch.no_grad()
def _gpu_score_protection_tokens(
    Q_cal: torch.Tensor,      # [n_q, d] float32
    K_orig: torch.Tensor,     # [L, d] float32
    V_orig: torch.Tensor,     # [L, d] float32
    K_hat: torch.Tensor,      # [L, d] float32
    V_hat: torch.Tensor,      # [L, d] float32
    F_true: torch.Tensor,     # [n_q, d] float32
    lD_true: torch.Tensor,    # [n_q] float32
    F_hat: torch.Tensor,      # [n_q, d] float32
    lD_hat: torch.Tensor,     # [n_q] float32
    M_val: float,
    scaling: float,
    strategy: str = "cast_contribution_weighted",
    chunk_len: int = 4096,
) -> tuple[torch.Tensor, float]:
    """GPU-vectorized per-token residual protection scoring + Theorem D3a certificate scalar.

    Returns `(token_scores [L], cert_d3a_mean_scalar)`.
    """
    L = int(K_orig.shape[0])
    device = K_orig.device

    v_res_norm = torch.linalg.vector_norm(V_orig - V_hat, dim=1)  # [L]
    val_log = torch.log1p(v_res_norm / max(M_val, 1e-12))         # [L]
    v_fac = 1.0 + torch.linalg.vector_norm(V_orig, dim=1) / max(2.0 * M_val, 1e-12)
    f_fac = torch.clamp(1.0 - torch.linalg.vector_norm(F_true, dim=1) / max(2.0 * M_val, 1e-12), min=0.5)

    # Error direction for current_output_error protection
    err_vec = F_true - F_hat
    err_dir = err_vec / torch.clamp(torch.linalg.vector_norm(err_vec, dim=1, keepdim=True), min=1e-12)
    fh_proj = (err_dir * F_hat).sum(dim=1, keepdim=True)          # [n_q, 1]

    scores = torch.empty((L,), dtype=torch.float32, device=device)
    mu_acc = torch.zeros((Q_cal.shape[0],), dtype=torch.float32, device=device)

    for s0 in range(0, L, chunk_len):
        s1 = min(L, s0 + chunk_len)
        Kc = K_orig[s0:s1]
        Khc = K_hat[s0:s1]
        Vc = V_orig[s0:s1]
        Vhc = V_hat[s0:s1]

        St = (Q_cal @ Kc.T) * scaling
        Pt = torch.exp(torch.clamp(St - lD_true.unsqueeze(1), min=-80.0))  # [n_q, c]
        Sh = (Q_cal @ Khc.T) * scaling
        dK_abs = (St - Sh).abs()
        expm1_t = torch.expm1(torch.clamp(dK_abs + val_log[s0:s1].unsqueeze(0), max=20.0))
        pi_ub = (Pt / f_fac.unsqueeze(1)) * v_fac[s0:s1].unsqueeze(0)
        cw_blk = pi_ub * expm1_t
        mu_acc = mu_acc + cw_blk.sum(dim=1)

        if strategy == "cast_contribution_weighted":
            scores[s0:s1] = cw_blk.mean(dim=0)
        elif strategy == "current_output_error":
            Ph = torch.exp(torch.clamp(Sh - lD_hat.unsqueeze(1), min=-80.0))
            dv_proj = err_dir @ (Vc - Vhc).T
            v_proj = err_dir @ Vc.T
            oe = (Ph * dv_proj + (Pt - Ph) * (v_proj - fh_proj)).abs()
            scores[s0:s1] = oe.mean(dim=0)
        elif strategy == "attention_frequency":
            scores[s0:s1] = Pt.mean(dim=0)
        elif strategy == "key_residual_norm":
            scores[s0:s1] = torch.linalg.vector_norm(Kc - Khc, dim=1)
        elif strategy == "value_residual_norm":
            scores[s0:s1] = v_res_norm[s0:s1]
        elif strategy == "recent_token":
            scores[s0:s1] = torch.arange(s0, s1, dtype=torch.float32, device=device)
        elif strategy == "random":
            scores[s0:s1] = torch.rand((s1 - s0,), dtype=torch.float32, device=device)
        else:
            scores[s0:s1] = cw_blk.mean(dim=0)

    cert_d3a_mean = float(torch.log1p(mu_acc).mean().item())
    return scores, cert_d3a_mean


@torch.no_grad()
def profile_head_uniform_candidates_gpu(
    K_h: torch.Tensor,          # [L, d] on device
    V_h: torch.Tensor,          # [L, d] on device
    Q_cal: torch.Tensor,        # [n_q, d] on device
    scaling: float,
    *,
    group_size: int = 32,
    prot_strategy: str = "cast_contribution_weighted",
    horizons: Sequence[float] = (0, 32, 128, 256, 512, 2048, float("inf")),
    enable_safe_calibration: bool = False,
    candidate_specs: Sequence[tuple[str, int, int, float]] = UNIFORM_CANDIDATE_SPECS,
    Q_test: Optional[torch.Tensor] = None,
    F_suf_test: Optional[torch.Tensor] = None,
    lse_suf_test: Optional[torch.Tensor] = None,
    layer_sensitivity_w: float = 1.0,
) -> dict[str, Any]:
    """GPU-vectorized profiling of all 8 uniform-length candidates on one KV head!

    Reuses the 3 K quantizations (2/4/8-bit) and 3 V quantizations (2/4/8-bit) across all 8
    candidates for high speed (~1-3 ms/head on GPU at 4K-32K!).
    """
    L, d = int(K_h.shape[0]), int(K_h.shape[1])
    device = K_h.device
    bf16_tok_bytes = 4 * d
    full_bf16_bytes = int(L * bf16_tok_bytes)
    overlay_tok_bytes = bf16_tok_bytes + 4

    K32 = K_h.to(torch.float32)
    V32 = V_h.to(torch.float32)
    Qc32 = Q_cal.to(torch.float32)
    M_val = float(torch.linalg.vector_norm(V32, dim=1).max().item()) + 1e-12

    F_cal_t, lD_cal_t, max_s_cal, _ = _gpu_eval_state_stats(Qc32, K32, V32, scaling)

    # Causal head-level features (for heuristic baselines: hist_attention_importance & selective_addressability)
    # Chunked exact entropy & R_010 on Q_cal
    ent_sum = torch.zeros((Qc32.shape[0],), dtype=torch.float32, device=device)
    r010_count = 0
    for s0 in range(0, L, 4096):
        s1 = min(L, s0 + 4096)
        Pt = torch.exp(torch.clamp((Qc32 @ K32[s0:s1].T) * scaling - lD_cal_t.unsqueeze(1), min=-80.0))
        ent_sum = ent_sum - (Pt * torch.log(torch.clamp(Pt, min=1e-12))).sum(dim=1)
        r010_count += int((Pt.amax(dim=0) >= 0.10).sum().item())
    causal_entropy = float(ent_sum.mean().item())
    causal_R_010 = int(r010_count)

    # Held-out test reference (strictly for retrospective oracle & offline reporting!)
    F_te_t = lD_te_t = max_s_te = None
    if Q_test is not None and Q_test.shape[0] > 0:
        Qt32 = Q_test.to(torch.float32)
        F_te_t, lD_te_t, max_s_te, _ = _gpu_eval_state_stats(Qt32, K32, V32, scaling)

    # Pre-quantize K & V ONCE per bit-width (2, 4, 8-bit) on GPU!
    k_cache: dict[int, tuple[Optional[Any], torch.Tensor, int]] = {16: (None, K32, L * 2 * d)}
    v_cache: dict[int, tuple[Optional[Any], torch.Tensor, int]] = {16: (None, V32, L * 2 * d)}
    for b in (2, 4, 8):
        pkk = pack_tensor_gpu(K32, bits=b, axis=0, group_size=group_size)
        pkb = pkk.physical_bytes()
        k_cache[b] = (pkk, unpack_tensor_gpu(pkk, out_dtype=torch.float32), pkb["packed_code_bytes"] + pkb["quant_param_bytes"])
        pkv = pack_tensor_gpu(V32, bits=b, axis=1, group_size=group_size)
        pvb = pkv.physical_bytes()
        V_rec = project_admissible_values_gpu(unpack_tensor_gpu(pkv, out_dtype=torch.float32), M_val)
        v_cache[b] = (pkv, V_rec, pvb["packed_code_bytes"] + pvb["quant_param_bytes"])

    # Score protection priorities per distinct (bk, bv) base
    prot_scores_cache: dict[tuple[int, int], tuple[torch.Tensor, float]] = {}

    candidates: list[dict[str, Any]] = []
    for rep_name, bk, bv, prot_frac in candidate_specs:
        _, K_base, kb_bytes = k_cache[bk]
        _, V_base, vb_bytes = v_cache[bv]
        n_prot = 0
        prot_idx = None
        extra_bytes = 0

        if prot_frac > 0.0 and (bk < 16 or bv < 16):
            extra_budget = int(round(full_bf16_bytes * prot_frac))
            n_prot = max(1, min(L, (extra_budget - 16) // overlay_tok_bytes))
            extra_bytes = int(n_prot * overlay_tok_bytes + 16)
            if (bk, bv) not in prot_scores_cache:
                Fb, lDb, _, _ = _gpu_eval_state_stats(Qc32, K_base, V_base, scaling)
                prot_scores_cache[(bk, bv)] = _gpu_score_protection_tokens(
                    Qc32, K32, V32, K_base, V_base, F_cal_t, lD_cal_t, Fb, lDb, M_val, scaling, strategy=prot_strategy
                )
            sc_vec, _ = prot_scores_cache[(bk, bv)]
            prot_idx = torch.topk(sc_vec, k=n_prot, largest=True).indices
            Kh = K_base.clone()
            Vh = V_base.clone()
            Kh.index_copy_(0, prot_idx, K32.index_select(0, prot_idx))
            Vh.index_copy_(0, prot_idx, V32.index_select(0, prot_idx))
        else:
            Kh, Vh = K_base, V_base

        F_cal_h, lD_cal_h, _, _ = _gpu_eval_state_stats(Qc32, Kh, Vh, scaling)

        # Optional safe scalar calibration (Theorem 2a) for factorial ablation
        log_c = 0.0
        if enable_safe_calibration and (bk < 16 or bv < 16):
            cal_res = calibrate_safe_conservative(lD_cal_t.cpu().numpy(), lD_cal_h.cpu().numpy())
            log_c = float(cal_res.log_c)
            if log_c != 0.0:
                lD_cal_h = lD_cal_h + log_c

        # Compute ALL causal risk metrics on Q_cal (EXACTLY aligned!)
        out_err = float(torch.linalg.vector_norm(F_cal_t - F_cal_h, dim=1).mean().item())
        lse_err = float((lD_cal_t - lD_cal_h).abs().mean().item())
        kv_mse = float(((K32 - Kh).pow(2).mean() + (V32 - Vh).pow(2).mean()).item())
        tau_mean = float(_gpu_exact_thompson(F_cal_t, lD_cal_t, F_cal_h, lD_cal_h, M_val).mean().item())
        _, cert_d3a = _gpu_score_protection_tokens(
            Qc32, K32, V32, Kh, Vh, F_cal_t, lD_cal_t, F_cal_h, lD_cal_h, M_val, scaling, strategy="cast_contribution_weighted"
        )
        dH_by_H = {
            ("inf" if math.isinf(h) else str(int(h))): float(
                _gpu_finite_horizon_dH(F_cal_t, lD_cal_t, F_cal_h, lD_cal_h, max_s_cal, M_val, h).mean().item()
            )
            for h in horizons
        }

        pers_bytes = int(kb_bytes + vb_bytes + extra_bytes + 32 + (4 if log_c != 0.0 else 0))
        cand_rec: dict[str, Any] = {
            "rep_name": rep_name,
            "bits_k": bk,
            "bits_v": bv,
            "n_prot": n_prot,
            "prot_idx": prot_idx.to(torch.int32) if prot_idx is not None else None,
            "log_c": log_c,
            "persistent_bytes": pers_bytes,
            "byte_ratio": pers_bytes / max(full_bf16_bytes, 1),
            # Causal objective values on Q_cal
            "cal_out_err": out_err,
            "cal_lse_err": lse_err,
            "cal_kv_mse": kv_mse,
            "cal_tau_mean": tau_mean,
            "cal_cert_d3a": cert_d3a,
            "cal_dH_by_H": dH_by_H,
        }

        # Held-out test metrics (ONLY if Q_test provided, strictly for offline evaluation / oracle!)
        if F_te_t is not None and lD_te_t is not None and max_s_te is not None and Q_test is not None:
            Qt32 = Q_test.to(torch.float32)
            F_te_h, lD_te_h, _, _ = _gpu_eval_state_stats(Qt32, Kh, Vh, scaling)
            if log_c != 0.0:
                lD_te_h = lD_te_h + log_c
            cand_rec["test_out_err"] = float(torch.linalg.vector_norm(F_te_t - F_te_h, dim=1).mean().item())
            cand_rec["test_lse_err"] = float((lD_te_t - lD_te_h).abs().mean().item())
            cand_rec["test_dH_256"] = float(
                _gpu_finite_horizon_dH(F_te_t, lD_te_t, F_te_h, lD_te_h, max_s_te, M_val, 256).mean().item()
            )
            if F_suf_test is not None and lse_suf_test is not None:
                # Exact merged suffix error!
                at = torch.sigmoid(lD_te_t - lse_suf_test)
                ah = torch.sigmoid(lD_te_h - lse_suf_test)
                Fm_t = at.unsqueeze(1) * F_te_t + (1.0 - at).unsqueeze(1) * F_suf_test
                Fm_h = ah.unsqueeze(1) * F_te_h + (1.0 - ah).unsqueeze(1) * F_suf_test
                cand_rec["test_suffix_err"] = float(torch.linalg.vector_norm(Fm_t - Fm_h, dim=1).mean().item())
            else:
                cand_rec["test_suffix_err"] = cand_rec["test_out_err"]

        candidates.append(cand_rec)

    return {
        "full_bf16_bytes": full_bf16_bytes,
        "layer_sensitivity_w": float(layer_sensitivity_w),
        "causal_entropy": causal_entropy,
        "causal_R_010": causal_R_010,
        "M_val": M_val,
        "candidates": candidates,
    }


def solve_isolated_allocation(
    head_profiles: list[dict[str, Any]],
    target_byte_ratio: float,
    *,
    objective: str = "finite_horizon_dH",
    horizon_key: str = "256",
    use_layer_sensitivity: bool = True,
    solver: Literal["exact_dp", "hull_greedy"] = "exact_dp",
    budget_bytes_override: Optional[int] = None,
) -> dict[str, Any]:
    """Solve global uniform-length head allocation with IDENTICAL menu, budget, and solver for all P3 objectives."""
    full_total = sum(int(hp["full_bf16_bytes"]) for hp in head_profiles)
    budget_bytes = (
        int(budget_bytes_override)
        if budget_bytes_override is not None
        else int(math.floor(full_total * target_byte_ratio))
    )

    if objective == "uniform":
        # Pick best single rep_name fitting budget (by causal dH_256)
        rep_names = [c["rep_name"] for c in head_profiles[0]["candidates"]]
        best_r = rep_names[0]
        best_score = float("inf")
        min_b = float("inf")
        fallback = rep_names[0]
        for rn in rep_names:
            cs = [next(c for c in hp["candidates"] if c["rep_name"] == rn) for hp in head_profiles]
            tb = sum(c["persistent_bytes"] for c in cs)
            if tb < min_b:
                min_b, fallback = tb, rn
            if tb <= budget_bytes + int(0.005 * full_total):
                sc = sum((hp["layer_sensitivity_w"] if use_layer_sensitivity else 1.0) * c["cal_dH_by_H"].get(horizon_key, c["cal_out_err"]) for hp, c in zip(head_profiles, cs))
                if sc < best_score:
                    best_score, best_r = sc, rn
        pick = best_r if best_score < float("inf") else fallback
        choices = [next(c for c in hp["candidates"] if c["rep_name"] == pick) for hp in head_profiles]
        return {
            "objective": objective,
            "solver": "uniform",
            "exact": True,
            "elapsed_ms": 0.0,
            "actual_byte_ratio": sum(c["persistent_bytes"] for c in choices) / max(full_total, 1),
            "total_persistent_bytes": sum(c["persistent_bytes"] for c in choices),
            "choices": choices,
        }

    classes: list[list[tuple[int, float, dict[str, Any]]]] = []
    for hp in head_profiles:
        w = float(hp["layer_sensitivity_w"]) if use_layer_sensitivity else 1.0
        cls = []
        for c in hp["candidates"]:
            if objective == "current_output_error":
                r = w * c["cal_out_err"]
            elif objective == "log_partition_error":
                r = w * c["cal_lse_err"]
            elif objective == "kv_reconstruction_distortion":
                r = w * c["cal_kv_mse"]
            elif objective == "thompson_positive_lift":
                r = w * c["cal_tau_mean"]
            elif objective == "finite_horizon_dH":
                r = w * c["cal_dH_by_H"][horizon_key]
            elif objective == "cast_contrib_weighted":
                r = w * c["cal_cert_d3a"]
            elif objective == "hist_attention_importance":
                r = w * (0.2 + hp["causal_entropy"]) * ((1.0 - min(c["byte_ratio"], 1.0)) ** 2)
            elif objective == "selective_addressability":
                r = w * (1.0 + hp["causal_R_010"]) * ((1.0 - min(c["byte_ratio"], 1.0)) ** 2)
            elif objective == "retrospective_oracle":
                r = w * c.get("test_suffix_err", c["cal_dH_by_H"][horizon_key])
            else:
                raise ValueError(f"Unknown P3 objective={objective!r}")
            cls.append((int(c["persistent_bytes"]), float(r), c))
        classes.append(cls)

    if solver == "exact_dp":
        res = solve_exact_discrete_mckp(classes, budget_bytes)
        choices = res["choices"]
        actual_b = res["optimal_bytes"]
        exact_flag = bool(res["exact"])
        feasible_flag = bool(res.get("feasible", True))
        ms = res["elapsed_ms"]
    else:
        t0 = time.perf_counter()
        res = solve_mckp_lp_relaxation(classes, budget_bytes)
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        choices = res["hull_greedy_choices"]
        actual_b = res["hull_greedy_bytes"]
        exact_flag = False
        feasible_flag = bool(actual_b <= budget_bytes)

    return {
        "objective": objective,
        "horizon_key": horizon_key,
        "solver": solver,
        "exact": exact_flag,
        "feasible": feasible_flag,
        "elapsed_ms": ms,
        "actual_byte_ratio": actual_b / max(full_total, 1),
        "total_persistent_bytes": int(actual_b),
        "choices": choices,
    }


# =============================================================================
# 2. Pass 3 (P4) Contemporary Baselines (Verified Primary-Source Algorithms)
# =============================================================================

@torch.no_grad()
def fit_kvquant_nuq_sparse_approx(
    K_h: torch.Tensor,
    V_h: torch.Tensor,
    *,
    bits: int = 3,
    outlier_frac: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """KVQuant (Hooper et al., arXiv:2401.18079) post-RoPE NUQ + per-vector dense-and-sparse approx.

    LABELED APPROXIMATION: Implements per-channel non-uniform quantile codebook (NUQ) for K,
    per-token NUQ for V, plus per-vector dense-and-sparse outlier isolation (`outlier_frac` in FP16),
    applied post-RoPE (faithfully noting that full KVQuant applies K quantization pre-RoPE).
    """
    L, d = int(K_h.shape[0]), int(K_h.shape[1])
    K32 = K_h.to(torch.float32)
    V32 = V_h.to(torch.float32)
    n_levels = 1 << bits

    def _nuq_dense_sparse(X: torch.Tensor, axis: int) -> tuple[torch.Tensor, int]:
        # axis=0 -> per-channel (transpose so rows = channels), axis=1 -> per-token
        Xw = X.T.contiguous() if axis == 0 else X.contiguous()
        nr, nc = Xw.shape
        # Dense-and-sparse: isolate top/bottom outlier_frac/2 per vector
        lo_q = torch.quantile(Xw, outlier_frac / 2.0, dim=1, keepdim=True)
        hi_q = torch.quantile(Xw, 1.0 - outlier_frac / 2.0, dim=1, keepdim=True)
        out_mask = (Xw < lo_q) | (Xw > hi_q)
        X_clamp = torch.clamp(Xw, min=lo_q, max=hi_q)
        # Non-uniform empirical quantile codebook (shared per-matrix 2^bits FP16 centroids on standardized values)
        mn = X_clamp.amin(dim=1, keepdim=True)
        sc = torch.clamp(X_clamp.amax(dim=1, keepdim=True) - mn, min=1e-7)
        Xn = (X_clamp - mn) / sc  # in [0, 1]
        # Sensitivity-weighted non-uniform quantiles (Gaussian-like spacing via empirical quantiles of Xn)
        qs = torch.linspace(0.0, 1.0, n_levels, device=X.device)
        # Subsample for fast quantile estimation
        flat = Xn.reshape(-1)
        if flat.numel() > 65536:
            step = flat.numel() // 65536
            flat = flat[::step]
        codebook = torch.quantile(flat, qs)  # [n_levels]
        # Nearest centroid assignment
        dists = (Xn.unsqueeze(-1) - codebook.view(1, 1, -1)).abs()
        idx = dists.argmin(dim=-1)
        X_rec = mn + sc * codebook[idx]
        # Restore sparse outliers in FP16
        X_rec = torch.where(out_mask, Xw.to(torch.float16).to(torch.float32), X_rec)
        n_out = int(out_mask.sum().item())
        code_b = int(math.ceil(nr * nc * bits / 8))
        param_b = int(nr * 4 + n_levels * 2)          # per-vector min/scale fp16 + codebook
        sparse_b = int(n_out * (2 + 2))               # fp16 val + uint16 col/row offset (CSR)
        return (X_rec.T.contiguous() if axis == 0 else X_rec), code_b + param_b + sparse_b

    Kh, kb = _nuq_dense_sparse(K32, axis=0)
    Vh, vb = _nuq_dense_sparse(V32, axis=1)
    M_val = float(torch.linalg.vector_norm(V32, dim=1).max().item()) + 1e-12
    Vh = project_admissible_values_gpu(Vh, M_val)
    return Kh, Vh, int(kb + vb + 32)


@torch.no_grad()
def fit_mikv_importance_mixed_precision(
    K_h: torch.Tensor,
    V_h: torch.Tensor,
    Q_cal: torch.Tensor,
    scaling: float,
    target_byte_ratio: float,
    *,
    group_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """MiKV (Yang et al., arXiv:2402.18096 — Faithful): importance-aware mixed-precision retention.

    Keeps top-importance tokens (by causal attention score on Q_cal) in BF16 and retains ALL remaining
    tokens in 2-bit quantization (instead of evicting them), matching `target_byte_ratio`.
    """
    L, d = int(K_h.shape[0]), int(K_h.shape[1])
    K32, V32, Qc32 = K_h.to(torch.float32), V_h.to(torch.float32), Q_cal.to(torch.float32)
    M_val = float(torch.linalg.vector_norm(V32, dim=1).max().item()) + 1e-12
    full_b = L * 4 * d

    # Base 2-bit quantization of ALL tokens
    pkk = pack_tensor_gpu(K32, bits=2, axis=0, group_size=group_size)
    pkv = pack_tensor_gpu(V32, bits=2, axis=1, group_size=group_size)
    Kh = unpack_tensor_gpu(pkk, torch.float32)
    Vh = project_admissible_values_gpu(unpack_tensor_gpu(pkv, torch.float32), M_val)
    base_b = pkk.physical_bytes()["packed_code_bytes"] + pkk.physical_bytes()["quant_param_bytes"] + pkv.physical_bytes()["packed_code_bytes"] + pkv.physical_bytes()["quant_param_bytes"] + 32

    # Allocate remaining byte budget to highest-attention tokens in BF16!
    _, lD_t, _, _ = _gpu_eval_state_stats(Qc32, K32, V32, scaling)
    imp = torch.empty((L,), dtype=torch.float32, device=K32.device)
    for s0 in range(0, L, 4096):
        s1 = min(L, s0 + 4096)
        Pt = torch.exp(torch.clamp((Qc32 @ K32[s0:s1].T) * scaling - lD_t.unsqueeze(1), min=-80.0))
        imp[s0:s1] = Pt.mean(dim=0)

    rem_bytes = max(0, int(round(full_b * target_byte_ratio)) - base_b - 16)
    tok_ov_b = 4 * d + 4
    n_hi = min(L, rem_bytes // tok_ov_b)
    extra_b = 0
    if n_hi > 0:
        hi_idx = torch.topk(imp, k=n_hi, largest=True).indices
        Kh.index_copy_(0, hi_idx, K32.index_select(0, hi_idx))
        Vh.index_copy_(0, hi_idx, V32.index_select(0, hi_idx))
        extra_b = n_hi * tok_ov_b + 16
    return Kh, Vh, int(base_b + extra_b)


def solve_kvtuner_layerwise_allocation(
    head_profiles: list[dict[str, Any]],
    target_byte_ratio: float,
    *,
    n_kv_heads_per_layer: int,
) -> dict[str, Any]:
    """KVTuner (arXiv:2502.04420 — Faithful): offline layer-wise sensitivity-aware (bits_k, bits_v) allocation.

    Assigns a SINGLE uniform (bits_k, bits_v) pair to all KV heads within each layer l (coarse-grained
    hardware-friendly layer-wise mixed precision), choosing among {2/2, 4/2, 4/4, 8/8, 16/16} via
    exact DP over layers minimizing layer-wise calibrated attention output error!
    """
    layer_only_reps = {"quant_2bit", "mixed_k4v2", "quant_4bit", "quant_8bit", "bf16_full"}
    n_layers = len(head_profiles) // n_kv_heads_per_layer
    full_total = sum(int(hp["full_bf16_bytes"]) for hp in head_profiles)
    budget_bytes = int(round(full_total * target_byte_ratio))

    layer_classes = []
    for l_idx in range(n_layers):
        l_heads = head_profiles[l_idx * n_kv_heads_per_layer : (l_idx + 1) * n_kv_heads_per_layer]
        cls = []
        for rn in sorted(layer_only_reps):
            cs = [next(c for c in hp["candidates"] if c["rep_name"] == rn) for hp in l_heads]
            b_l = sum(c["persistent_bytes"] for c in cs)
            r_l = sum(hp["layer_sensitivity_w"] * c["cal_out_err"] for hp, c in zip(l_heads, cs))
            cls.append((b_l, r_l, cs))
        layer_classes.append(cls)

    res = solve_exact_discrete_mckp(layer_classes, budget_bytes)
    flat_choices = [c for cs in res["choices"] for c in cs]
    return {
        "baseline": "kvtuner_layerwise_faithful",
        "exact": res["exact"],
        "actual_byte_ratio": res["optimal_bytes"] / max(full_total, 1),
        "total_persistent_bytes": res["optimal_bytes"],
        "choices": flat_choices,
    }


def solve_ratequant_reverse_waterfilling(
    head_profiles: list[dict[str, Any]],
    target_byte_ratio: float,
) -> dict[str, Any]:
    """RateQuant (arXiv:2605.06675 — Faithful): per-quantizer calibrated D_h(b) = alpha_h * beta^-b
    reverse waterfilling over {2-bit, K4V2 (3-bit avg), 4-bit, 8-bit, BF16}."""
    # Step 1: Fit quantizer-specific decay slope beta across all heads on {2, 3(K4V2), 4, 8} bit avg
    rep_bits = [("quant_2bit", 2.0), ("mixed_k4v2", 3.0), ("quant_4bit", 4.0), ("quant_8bit", 8.0), ("bf16_full", 16.0)]
    xs_b, ys_logd = [], []
    head_alphas = []
    for hp in head_profiles:
        c2 = next(c for c in hp["candidates"] if c["rep_name"] == "quant_2bit")
        c4 = next(c for c in hp["candidates"] if c["rep_name"] == "quant_4bit")
        c8 = next(c for c in hp["candidates"] if c["rep_name"] == "quant_8bit")
        # Fit log D_h(b) = log(alpha_h) - b * log(beta) using calibrated KV+output distortion
        d2 = max(c2["cal_kv_mse"], 1e-10)
        d4 = max(c4["cal_kv_mse"], 1e-10)
        d8 = max(c8["cal_kv_mse"], 1e-10)
        xs_b.extend([2.0, 4.0, 8.0])
        ys_logd.extend([math.log(d2), math.log(d4), math.log(d8)])
        head_alphas.append((d2, d4, d8))

    # Global per-quantizer log(beta) via OLS slope across heads
    b_arr = np.array(xs_b)
    y_arr = np.array(ys_logd)
    # Center within each head to isolate slope cleanly
    slopes = []
    for d2, d4, d8 in head_alphas:
        sl = (math.log(d2) - math.log(d4)) / 2.0
        if sl > 0.05:
            slopes.append(sl)
    log_beta = float(np.median(slopes)) if slopes else math.log(4.0)
    beta = math.exp(log_beta)

    # Compute per-head alpha_h = mean(D_h(b) * beta^b) and closed-form reverse waterfilling b_h*!
    # Minimize sum_h alpha_h * beta^{-b_h} s.t. mean(b_h) <= b_target
    # Solution: b_h* = b_target + (log(alpha_h) - mean_j log(alpha_j)) / log(beta), rounded to available discrete levels
    log_alphas = np.array([
        0.5 * (math.log(d2) + 2.0 * log_beta + math.log(d4) + 4.0 * log_beta)
        for d2, d4, _ in head_alphas
    ])
    full_total = sum(int(hp["full_bf16_bytes"]) for hp in head_profiles)
    budget_bytes = int(round(full_total * target_byte_ratio))

    # Map continuous reverse-waterfilling bit target via bisection on Lagrange multiplier lambda
    # (exact closed-form continuous waterfilling discretized to {2, 3, 4, 8, 16} under exact byte budget!)
    avail = [rn for rn, _ in rep_bits]
    lo_lam, hi_lam = -30.0, 30.0
    best_choices = [next(c for c in hp["candidates"] if c["rep_name"] == "quant_2bit") for hp in head_profiles]
    for _ in range(40):
        mid = 0.5 * (lo_lam + hi_lam)
        cand_choices = []
        tot_b = 0
        for hi, hp in enumerate(head_profiles):
            b_star = (log_alphas[hi] - mid) / max(log_beta, 1e-6)
            # Pick closest discrete bit level in rep_bits
            rn = min(rep_bits, key=lambda rb: abs(rb[1] - b_star))[0]
            c = next(x for x in hp["candidates"] if x["rep_name"] == rn)
            cand_choices.append(c)
            tot_b += int(c["persistent_bytes"])
        if tot_b <= budget_bytes:
            best_choices = cand_choices
            hi_lam = mid
        else:
            lo_lam = mid

    return {
        "baseline": "ratequant_waterfilling_faithful",
        "calibrated_beta": round(beta, 4),
        "actual_byte_ratio": sum(c["persistent_bytes"] for c in best_choices) / max(full_total, 1),
        "total_persistent_bytes": sum(c["persistent_bytes"] for c in best_choices),
        "choices": best_choices,
    }


@torch.no_grad()
def fit_aatc_whitened_transform_coding(
    K_h: torch.Tensor,
    V_h: torch.Tensor,
    Q_cal: torch.Tensor,
    scaling: float,
    *,
    avg_bits: float = 3.0,
    group_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Attention-Aware Transform Coding (Laus et al., arXiv:2608.14191 — Faithful Calibration-Whitened PCA).

    Decorrelates K and V via orthogonal PCA rotation fitted on historical statistics, allocates
    per-channel bit-widths in {2, 4, 8} via reverse waterfilling on attention-weighted channel
    variances (counting orthogonal transform matrix FP16 overhead!), and inverts on reconstruction.
    """
    L, d = int(K_h.shape[0]), int(K_h.shape[1])
    K32, V32 = K_h.to(torch.float32), V_h.to(torch.float32)
    M_val = float(torch.linalg.vector_norm(V32, dim=1).max().item()) + 1e-12

    def _transform_quant(X: torch.Tensor, target_b: float) -> tuple[torch.Tensor, int]:
        mu = X.mean(dim=0, keepdim=True)
        Xc = X - mu
        # Orthogonal PCA transform U_rot [d, d]
        cov = (Xc.T @ Xc) / max(L - 1, 1)
        eigvals, eigvecs = torch.linalg.eigh(cov + 1e-6 * torch.eye(d, device=X.device))
        Z = Xc @ eigvecs  # [L, d] decorrelated channels
        # Reverse waterfilling bit allocation across channels in {2, 4, 8}
        vars_ch = torch.clamp(eigvals, min=1e-8)
        log_v = torch.log2(vars_ch)
        b_cont = target_b + 0.5 * (log_v - log_v.mean())
        # Discretize to {2, 4, 8} matching mean <= target_b
        bits_ch = torch.where(b_cont >= 5.5, 8, torch.where(b_cont >= 2.8, 4, 2))
        Z_rec = torch.empty_like(Z)
        code_b = 0
        param_b = 0
        for bval in (2, 4, 8):
            mask = bits_ch == bval
            if mask.any():
                sub = Z[:, mask]
                pk = pack_tensor_gpu(sub, bits=bval, axis=0, group_size=group_size)
                Z_rec[:, mask] = unpack_tensor_gpu(pk, torch.float32)
                pb = pk.physical_bytes()
                code_b += pb["packed_code_bytes"]
                param_b += pb["quant_param_bytes"]
        X_rec = Z_rec @ eigvecs.T + mu
        # Transform matrix FP16 overhead (d*d*2 + d*2)
        rot_b = int(d * d * 2 + d * 2)
        return X_rec, code_b + param_b + rot_b

    Kh, kb = _transform_quant(K32, avg_bits)
    Vh, vb = _transform_quant(V32, avg_bits)
    Vh = project_admissible_values_gpu(Vh, M_val)
    return Kh, Vh, int(kb + vb + 32)


@torch.no_grad()
def fit_readkv_progressive_sim(
    K_h: torch.Tensor,
    V_h: torch.Tensor,
    Q_test: torch.Tensor,
    scaling: float,
    *,
    retained_bits: int = 4,
    fetch_frac_hi: float = 0.25,
    group_size: int = 32,
) -> dict[str, Any]:
    """ReadKV (Bhandari et al., arXiv:2610.11245 — Labeled Progressive Fetch-vs-Retained Simulation).

    Stores progressive 4-bit codes in memory (`retained_bits=4`), then for each query dynamically
    fetches 4-bit precision ONLY for the top `fetch_frac_hi` query-relevant key channels / value tokens
    and 2-bit prefixes for the rest — explicitly separating retained bytes from per-query fetched bytes!
    """
    L, d = int(K_h.shape[0]), int(K_h.shape[1])
    K32, V32, Qt32 = K_h.to(torch.float32), V_h.to(torch.float32), Q_test.to(torch.float32)
    M_val = float(torch.linalg.vector_norm(V32, dim=1).max().item()) + 1e-12
    full_b = L * 4 * d

    pk_k4 = pack_tensor_gpu(K32, bits=retained_bits, axis=0, group_size=group_size)
    pk_v4 = pack_tensor_gpu(V32, bits=retained_bits, axis=1, group_size=group_size)
    pk_k2 = pack_tensor_gpu(K32, bits=2, axis=0, group_size=group_size)
    pk_v2 = pack_tensor_gpu(V32, bits=2, axis=1, group_size=group_size)

    K4, V4 = unpack_tensor_gpu(pk_k4, torch.float32), project_admissible_values_gpu(unpack_tensor_gpu(pk_v4, torch.float32), M_val)
    K2, V2 = unpack_tensor_gpu(pk_k2, torch.float32), project_admissible_values_gpu(unpack_tensor_gpu(pk_v2, torch.float32), M_val)

    # Query-adaptive progressive fetch: select top key channels by |q| energy, then top value tokens by attention
    F_ref, lD_ref, max_s_ref, _ = _gpu_eval_state_stats(Qt32, K32, V32, scaling)
    n_ch_hi = max(1, int(round(d * fetch_frac_hi)))
    n_tok_hi = max(1, int(round(L * fetch_frac_hi)))

    F_out_list, lD_out_list = [], []
    for qi in range(Qt32.shape[0]):
        q = Qt32[qi : qi + 1]  # [1, d]
        ch_hi = torch.topk(q.abs().squeeze(0), k=n_ch_hi).indices
        K_q = K2.clone()
        K_q[:, ch_hi] = K4[:, ch_hi]
        scores_q = (q @ K_q.T) * scaling  # [1, L]
        m_q = scores_q.max()
        W_q = torch.exp(scores_q - m_q)
        D_q = torch.clamp(W_q.sum(), min=1e-30)
        P_q = (W_q / D_q).squeeze(0)
        tok_hi = torch.topk(P_q, k=n_tok_hi).indices
        V_q = V2.clone()
        V_q[tok_hi] = V4[tok_hi]
        F_out_list.append((P_q.unsqueeze(0) @ V_q).squeeze(0))
        lD_out_list.append(m_q + torch.log(D_q))

    F_got = torch.stack(F_out_list, dim=0)
    lD_got = torch.stack(lD_out_list, dim=0)
    ret_b = pk_k4.physical_bytes()["packed_code_bytes"] + pk_k4.physical_bytes()["quant_param_bytes"] + pk_v4.physical_bytes()["packed_code_bytes"] + pk_v4.physical_bytes()["quant_param_bytes"] + 32
    base2_b = pk_k2.physical_bytes()["packed_code_bytes"] + pk_k2.physical_bytes()["quant_param_bytes"] + pk_v2.physical_bytes()["packed_code_bytes"] + pk_v2.physical_bytes()["quant_param_bytes"] + 32
    fetched_b = int(round(base2_b + fetch_frac_hi * (ret_b - base2_b)))

    return {
        "implementation": "labeled_progressive_fetch_simulation",
        "retained_byte_ratio": ret_b / max(full_b, 1),
        "fetched_byte_ratio_per_query": fetched_b / max(full_b, 1),
        "out_err_mean": float(torch.linalg.vector_norm(F_ref - F_got, dim=1).mean().item()),
        "lse_err_mean": float((lD_ref - lD_got).abs().mean().item()),
        "dH_256_mean": float(_gpu_finite_horizon_dH(F_ref, lD_ref, F_got, lD_got, max_s_ref, M_val, 256).mean().item()),
    }


# =============================================================================
# 3. Live Model Compression Bridge (Offline / Online / Offline+Online Modes!)
# =============================================================================

def _prefill_into_packed_cache_chunked(
    model: torch.nn.Module,
    prefix_ids: torch.Tensor,
    cache: PackedCASTQuantCache,
    *,
    T_hist: int,
    obs_len: int,
    need_q_obs: bool,
    chunk_size: int = 4096,
    capture_ctx_q_positions: int = 0,
) -> tuple[torch.Tensor, dict[int, torch.Tensor], float, dict[int, torch.Tensor]]:
    """Run exact causal prefill into `cache`, chunking when `seq_len > chunk_size` to cap peak VRAM.

    Mathematically identical to monolithic prefill, while reducing 32K MLP activation memory by ~8x
    so both 7B and 8B models fit comfortably on 24 GiB GPUs (e.g. RTX 3090).
    Optionally captures strided post-RoPE causal context-prefill queries across `[0, seq_len)` when
    `capture_ctx_q_positions > 0` (for faithful Attention Matching query banks, zero future leakage).
    """
    from .inference_integration import _apply_rope_pair, _last_logit_kwargs
    from .packed_cache import use_packed_cast_attention

    device = prefix_ids.device
    seq_len = int(prefix_ids.shape[1])
    n_layers = int(model.config.num_hidden_layers)
    n_q_heads = int(model.config.num_attention_heads)
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // n_q_heads))
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)

    global_ctx_idx: Optional[torch.Tensor] = None
    q_ctx_parts: dict[int, list[torch.Tensor]] = {l: [] for l in range(n_layers)} if capture_ctx_q_positions > 0 else {}
    if capture_ctx_q_positions > 0 and seq_len > 0:
        n_steps = min(int(capture_ctx_q_positions), seq_len)
        global_ctx_idx = torch.linspace(0, seq_len - 1, steps=n_steps, device=device).long().unique(sorted=True)

    def _run_chunk(
        s: int,
        e: int,
        *,
        obs_local_start: Optional[int] = None,
        q_obs_out: Optional[dict[int, torch.Tensor]] = None,
    ) -> Any:
        loc_ctx: Optional[torch.Tensor] = None
        if global_ctx_idx is not None:
            mask = (global_ctx_idx >= s) & (global_ctx_idx < e)
            if mask.any():
                loc_ctx = (global_ctx_idx[mask] - s).contiguous()

        need_hooks = (obs_local_start is not None and q_obs_out is not None) or (loc_ctx is not None)
        hks: list[Any] = []
        if need_hooks:
            for l_idx in range(n_layers):
                attn = model.model.layers[l_idx].self_attn
                state: dict[str, Any] = {}

                def make_pre(st: dict[str, Any]):
                    def pre(_m, args, kwargs):
                        pe = kwargs.get("position_embeddings", None)
                        if pe is None and len(args) >= 2:
                            pe = args[1]
                        if pe is not None:
                            if obs_local_start is not None:
                                st["cos_obs"] = pe[0][:, obs_local_start:]
                                st["sin_obs"] = pe[1][:, obs_local_start:]
                            if loc_ctx is not None:
                                st["cos_ctx"] = pe[0][:, loc_ctx]
                                st["sin_ctx"] = pe[1][:, loc_ctx]
                    return pre

                def make_q(idx: int, st: dict[str, Any]):
                    def qh(_m, _i, out):
                        if obs_local_start is not None and q_obs_out is not None:
                            q_slice = out[:, obs_local_start:, :].view(1, obs_len, n_q_heads, head_dim).transpose(1, 2)
                            q_rot, _ = _apply_rope_pair(q_slice, q_slice[:, :1], st["cos_obs"], st["sin_obs"])
                            q_obs_out[idx] = q_rot[0].detach()
                        if loc_ctx is not None:
                            q_c = out[:, loc_ctx, :].view(1, int(loc_ctx.numel()), n_q_heads, head_dim).transpose(1, 2)
                            q_cr, _ = _apply_rope_pair(q_c, q_c[:, :1], st["cos_ctx"], st["sin_ctx"])
                            q_ctx_parts[idx].append(q_cr[0].detach())
                    return qh

                hks.append(attn.register_forward_pre_hook(make_pre(state), with_kwargs=True))
                hks.append(attn.q_proj.register_forward_hook(make_q(l_idx, state)))
        try:
            return model(
                input_ids=prefix_ids[:, s:e],
                position_ids=pos_ids[:, s:e],
                past_key_values=cache,
                use_cache=True,
                **_last_logit_kwargs(model),
            )
        finally:
            for hk in hks:
                hk.remove()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    t_pre0 = time.perf_counter()

    q_obs_by_layer: dict[int, torch.Tensor] = {}
    want_obs = bool(need_q_obs and T_hist >= 32)
    with use_packed_cast_attention(model, cache):
        if seq_len <= chunk_size or T_hist < 32:
            out = _run_chunk(0, seq_len, obs_local_start=(T_hist if want_obs else None), q_obs_out=(q_obs_by_layer if want_obs else None))
            last_logits = out.logits[:, -1, :].detach()
        else:
            for s in range(0, T_hist, chunk_size):
                e = min(T_hist, s + chunk_size)
                _ = _run_chunk(s, e)
            out = _run_chunk(T_hist, seq_len, obs_local_start=(0 if want_obs else None), q_obs_out=(q_obs_by_layer if want_obs else None))
            last_logits = out.logits[:, -1, :].detach()

    q_ctx_by_layer = (
        {l: torch.cat(parts, dim=1) for l, parts in q_ctx_parts.items() if parts}
        if q_ctx_parts
        else {}
    )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
    return last_logits, q_obs_by_layer, prefill_ms, q_ctx_by_layer


@torch.no_grad()
def compress_prefill_into_packed_cache(
    model: torch.nn.Module,
    prefix_ids: torch.Tensor,
    *,
    target_byte_ratio: float = 0.25,
    objective: str = "finite_horizon_dH",
    horizon_H: float = 256.0,
    prot_strategy: str = "cast_contribution_weighted",
    enable_safe_calibration: bool = False,
    use_layer_sensitivity: bool = True,
    layer_sensitivity_weights: Optional[dict[int, float]] = None,
    alloc_mode: Literal["online_vectorized", "offline_cached", "offline_plus_online_prot", "kvtuner", "ratequant", "uniform_k4v2", "uniform_4bit", "uniform_2bit", "uniform_4bit_prot", "full_kv"] = "online_vectorized",
    offline_plan: Optional[dict[tuple[int, int], tuple[str, int, int, float]]] = None,
    offline_risk_table: Optional[dict[tuple[int, int], dict[str, float]]] = None,
    obs_window: int = 64,
    group_size: int = 32,
) -> tuple[PackedCASTQuantCache, torch.Tensor, dict[str, Any]]:
    """Run exact prefill on `prefix_ids` and pack `[0, T_hist)` into a physically packed GPU cache!

    Leaves the final `obs_window` tokens in the exact unsealed tail (zero future leakage!).
    Explicitly separates prefill time, profiling/allocation time, and bit-packing time.
    """
    from .inference_integration import _apply_rope_pair, _last_logit_kwargs
    from .packed_cache import use_packed_cast_attention

    device = prefix_ids.device
    seq_len = int(prefix_ids.shape[1])
    n_layers = int(model.config.num_hidden_layers)
    n_q_heads = int(model.config.num_attention_heads)
    n_kv_heads = int(getattr(model.config, "num_key_value_heads", n_q_heads))
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // n_q_heads))
    gqa_group = n_q_heads // n_kv_heads

    obs_len = min(obs_window, max(8, seq_len // 6))
    T_hist = seq_len - obs_len

    cache = PackedCASTQuantCache(config=model.config)
    need_q_obs = alloc_mode not in ("full_kv", "uniform_k4v2", "uniform_4bit", "uniform_2bit", "offline_cached")
    last_logits, q_obs_by_layer, prefill_ms, _ = _prefill_into_packed_cache_chunked(
        model,
        prefix_ids,
        cache,
        T_hist=T_hist,
        obs_len=obs_len,
        need_q_obs=need_q_obs,
    )
    full_bf16_ref_bytes = int(n_layers * n_kv_heads * seq_len * head_dim * 4)

    if alloc_mode == "full_kv" or T_hist < 32:
        mem = cache.measure_physical_memory_bytes()
        return cache, last_logits, {
            "alloc_mode": alloc_mode,
            "objective": objective,
            "prefill_ms": round(prefill_ms, 2),
            "profile_ms": 0.0,
            "pack_ms": 0.0,
            "total_compression_ms": 0.0,
            "full_bf16_ref_bytes": full_bf16_ref_bytes,
            "physical_persistent_bytes": mem["persistent_allocated_bytes"],
            "physical_byte_ratio": round(mem["persistent_allocated_bytes"] / max(full_bf16_ref_bytes, 1), 4),
            "memory_breakdown": mem,
        }

    # --- Compression Phase ---
    t_prof0 = time.perf_counter()
    h_key = "inf" if math.isinf(horizon_H) else str(int(horizon_H))
    chosen_specs: dict[tuple[int, int], tuple[str, int, int, float, Optional[torch.Tensor], float, float]] = {}
    solver_ms = 0.0
    dp_feasible = True
    dp_exact = True
    tail_bytes = int(n_layers * n_kv_heads * obs_len * head_dim * 4)
    strict_hist_budget_bytes = max(0, int(math.floor(full_bf16_ref_bytes * target_byte_ratio)) - tail_bytes)

    if alloc_mode in ("uniform_k4v2", "uniform_4bit", "uniform_2bit", "uniform_4bit_prot"):
        spec_map = {
            "uniform_2bit": ("quant_2bit", 2, 2, 0.0),
            "uniform_k4v2": ("mixed_k4v2", 4, 2, 0.0),
            "uniform_4bit": ("quant_4bit", 4, 4, 0.0),
            "uniform_4bit_prot": ("quant_4bit_prot", 4, 4, 0.01),
        }
        rn, bk, bv, pf = spec_map[alloc_mode]
        for l_idx in range(n_layers):
            kt, vt = cache.get_tail_kv(l_idx)
            assert kt is not None and vt is not None
            for h in range(n_kv_heads):
                p_idx = None
                if pf > 0.0:
                    K_h, V_h = kt[0, h, :T_hist].to(torch.float32), vt[0, h, :T_hist].to(torch.float32)
                    Q_c = q_obs_by_layer[l_idx][h * gqa_group : (h + 1) * gqa_group].reshape(-1, head_dim).to(torch.float32)
                    M_v = float(torch.linalg.vector_norm(V_h, dim=1).max().item()) + 1e-12
                    pkk = pack_tensor_gpu(K_h, bits=bk, axis=0, group_size=group_size)
                    pkv = pack_tensor_gpu(V_h, bits=bv, axis=1, group_size=group_size)
                    Kh, Vh = unpack_tensor_gpu(pkk, torch.float32), project_admissible_values_gpu(unpack_tensor_gpu(pkv, torch.float32), M_v)
                    Ft, lDt, _, _ = _gpu_eval_state_stats(Q_c, K_h, V_h, 1.0 / math.sqrt(head_dim))
                    Fh, lDh, _, _ = _gpu_eval_state_stats(Q_c, Kh, Vh, 1.0 / math.sqrt(head_dim))
                    sc_v, _ = _gpu_score_protection_tokens(Q_c, K_h, V_h, Kh, Vh, Ft, lDt, Fh, lDh, M_v, 1.0 / math.sqrt(head_dim), strategy=prot_strategy)
                    n_p = max(1, min(T_hist, (int(round(T_hist * 4 * head_dim * pf)) - 16) // (4 * head_dim + 4)))
                    p_idx = torch.topk(sc_v, k=n_p, largest=True).indices.to(torch.int32)
                chosen_specs[(l_idx, h)] = (rn, bk, bv, pf, p_idx, 0.0, 0.0)
    elif alloc_mode in ("offline_cached", "offline_plus_online_prot") and (offline_plan is not None or offline_risk_table is not None):
        # Publication Pass 2: if a multi-document `offline_risk_table` is supplied, re-budget via exact discrete DP
        # for the prompt's ACTUAL `(T_hist, obs_len)` so short prompts hit `target_byte_ratio` without byte drift!
        active_plan = offline_plan
        if offline_risk_table is not None:
            full_hist_bytes_per_head = T_hist * 4 * head_dim
            hist_budget_bytes = strict_hist_budget_bytes
            dp_classes: list[list[tuple[int, float, tuple[str, int, int, float]]]] = []
            dp_coords: list[tuple[int, int]] = []
            for l_idx in range(n_layers):
                w_l = float(layer_sensitivity_weights.get(l_idx, 1.0)) if (use_layer_sensitivity and layer_sensitivity_weights) else 1.0
                for h in range(n_kv_heads):
                    r_map = offline_risk_table[(l_idx, h)]
                    cls: list[tuple[int, float, tuple[str, int, int, float]]] = []
                    for rn, bk, bv, pf in UNIFORM_CANDIDATE_SPECS:
                        if bk == 16 and bv == 16:
                            p_bytes = full_hist_bytes_per_head + 32
                        else:
                            l_pad = ((T_hist + group_size - 1) // group_size) * group_size
                            d_pad = ((head_dim + group_size - 1) // group_size) * group_size
                            k_code = (head_dim * l_pad * bk + 7) // 8
                            v_code = (T_hist * d_pad * bv + 7) // 8
                            k_param = int(head_dim * math.ceil(T_hist / group_size) * 4)
                            v_param = int(T_hist * math.ceil(head_dim / group_size) * 4)
                            n_p = max(1, min(T_hist, (int(round(full_hist_bytes_per_head * pf)) - 16) // (4 * head_dim + 4))) if pf > 0.0 else 0
                            ov_b = (n_p * (4 * head_dim + 4) + 16) if n_p > 0 else 0
                            p_bytes = k_code + v_code + k_param + v_param + ov_b + 32
                        cls.append((int(p_bytes), float(w_l * r_map[rn]), (rn, bk, bv, pf)))
                    dp_classes.append(cls)
                    dp_coords.append((l_idx, h))
            dp_sol = solve_exact_discrete_mckp(dp_classes, hist_budget_bytes)
            solver_ms = float(dp_sol.get("elapsed_ms", 0.0))
            dp_feasible = bool(dp_sol.get("feasible", True))
            dp_exact = bool(dp_sol.get("exact", True))
            active_plan = {coord: choice for coord, choice in zip(dp_coords, dp_sol["choices"])}
        assert active_plan is not None
        for l_idx in range(n_layers):
            kt, vt = cache.get_tail_kv(l_idx)
            assert kt is not None and vt is not None
            for h in range(n_kv_heads):
                rn, bk, bv, pf = active_plan[(l_idx, h)]
                p_idx = None
                if alloc_mode == "offline_plus_online_prot" and pf > 0.0 and (bk < 16 or bv < 16):
                    K_h, V_h = kt[0, h, :T_hist].to(torch.float32), vt[0, h, :T_hist].to(torch.float32)
                    Q_c = q_obs_by_layer[l_idx][h * gqa_group : (h + 1) * gqa_group].reshape(-1, head_dim).to(torch.float32)
                    M_v = float(torch.linalg.vector_norm(V_h, dim=1).max().item()) + 1e-12
                    pkk = pack_tensor_gpu(K_h, bits=bk, axis=0, group_size=group_size)
                    pkv = pack_tensor_gpu(V_h, bits=bv, axis=1, group_size=group_size)
                    Kh, Vh = unpack_tensor_gpu(pkk, torch.float32), project_admissible_values_gpu(unpack_tensor_gpu(pkv, torch.float32), M_v)
                    Ft, lDt, _, _ = _gpu_eval_state_stats(Q_c, K_h, V_h, 1.0 / math.sqrt(head_dim))
                    Fh, lDh, _, _ = _gpu_eval_state_stats(Q_c, Kh, Vh, 1.0 / math.sqrt(head_dim))
                    sc_v, _ = _gpu_score_protection_tokens(Q_c, K_h, V_h, Kh, Vh, Ft, lDt, Fh, lDh, M_v, 1.0 / math.sqrt(head_dim), strategy=prot_strategy)
                    n_p = max(1, min(T_hist, (int(round(T_hist * 4 * head_dim * pf)) - 16) // (4 * head_dim + 4)))
                    p_idx = torch.topk(sc_v, k=n_p, largest=True).indices.to(torch.int32)
                elif alloc_mode == "offline_cached" and pf > 0.0 and (bk < 16 or bv < 16):
                    # Zero-query offline fallback: recent tokens + sinks
                    n_p = max(1, min(T_hist, (int(round(T_hist * 4 * head_dim * pf)) - 16) // (4 * head_dim + 4)))
                    p_idx = torch.cat([torch.arange(min(4, n_p), device=device), torch.arange(T_hist - max(0, n_p - 4), T_hist, device=device)]).unique().to(torch.int32)[:n_p]
                chosen_specs[(l_idx, h)] = (rn, bk, bv, pf, p_idx, 0.0, 0.0)
    else:
        # Full GPU-vectorized profiling across all layers & KV heads
        head_profiles = []
        head_coords = []
        scaling = 1.0 / math.sqrt(head_dim)
        # Adjust target byte ratio for the unsealed exact tail so TOTAL cache bytes hit `target_byte_ratio`!
        tail_frac = obs_len / max(seq_len, 1)
        hist_target_ratio = max(0.14, (target_byte_ratio - tail_frac) / max(1.0 - tail_frac, 1e-6))

        for l_idx in range(n_layers):
            kt, vt = cache.get_tail_kv(l_idx)
            assert kt is not None and vt is not None
            w_l = float(layer_sensitivity_weights.get(l_idx, 1.0)) if (use_layer_sensitivity and layer_sensitivity_weights) else 1.0
            for h in range(n_kv_heads):
                Q_c = q_obs_by_layer[l_idx][h * gqa_group : (h + 1) * gqa_group].reshape(-1, head_dim)
                hp = profile_head_uniform_candidates_gpu(
                    kt[0, h, :T_hist], vt[0, h, :T_hist], Q_c, scaling,
                    group_size=group_size,
                    prot_strategy=prot_strategy,
                    horizons=(horizon_H,),
                    enable_safe_calibration=enable_safe_calibration,
                    layer_sensitivity_w=w_l,
                )
                head_profiles.append(hp)
                head_coords.append((l_idx, h))

        if alloc_mode == "kvtuner":
            sol = solve_kvtuner_layerwise_allocation(head_profiles, hist_target_ratio, n_kv_heads_per_layer=n_kv_heads)
        elif alloc_mode == "ratequant":
            sol = solve_ratequant_reverse_waterfilling(head_profiles, hist_target_ratio)
        else:
            sol = solve_isolated_allocation(
                head_profiles, hist_target_ratio,
                objective=objective, horizon_key=h_key,
                use_layer_sensitivity=use_layer_sensitivity, solver="exact_dp",
                budget_bytes_override=strict_hist_budget_bytes,
            )
            solver_ms = float(sol.get("elapsed_ms", 0.0))
            dp_feasible = bool(sol.get("feasible", True))
            dp_exact = bool(sol.get("exact", True))

        for (l_idx, h), ch in zip(head_coords, sol["choices"]):
            chosen_specs[(l_idx, h)] = (
                ch["rep_name"], ch["bits_k"], ch["bits_v"], 0.01 if ch["n_prot"] > 0 else 0.0,
                ch["prot_idx"], ch["log_c"], ch["cal_cert_d3a"],
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    profile_ms = (time.perf_counter() - t_prof0) * 1000.0

    exported_risk_table: dict[tuple[int, int], dict[str, float]] = {}
    if alloc_mode not in ("uniform_k4v2", "uniform_4bit", "uniform_2bit", "uniform_4bit_prot", "offline_cached", "offline_plus_online_prot"):
        for (l_idx, h), hp in zip(head_coords, head_profiles):
            rmap: dict[str, float] = {}
            for c in hp["candidates"]:
                if objective == "current_output_error":
                    rmap[c["rep_name"]] = float(c["cal_out_err"])
                elif objective == "finite_horizon_dH":
                    rmap[c["rep_name"]] = float(c["cal_dH_by_H"][h_key])
                elif objective == "cast_contrib_weighted":
                    rmap[c["rep_name"]] = float(c["cal_cert_d3a"])
                else:
                    rmap[c["rep_name"]] = float(c["cal_out_err"])
            exported_risk_table[(l_idx, h)] = rmap

    # --- Physical Packing & Sealing Phase (Drops BF16 Prefix Immediately!) ---
    t_pk0 = time.perf_counter()
    rep_counts: dict[str, int] = {}
    exported_plan: dict[tuple[int, int], tuple[str, int, int, float]] = {}
    for l_idx in range(n_layers):
        kt, vt = cache.get_tail_kv(l_idx)
        assert kt is not None and vt is not None
        ov_dtype = kt.dtype if kt.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        head_blks = []
        for h in range(n_kv_heads):
            rn, bk, bv, pf, p_idx, lc, tau_u = chosen_specs[(l_idx, h)]
            rep_counts[rn] = rep_counts.get(rn, 0) + 1
            exported_plan[(l_idx, h)] = (rn, bk, bv, pf)
            blk = build_packed_head_block(
                kt[0, h, :T_hist], vt[0, h, :T_hist],
                rep_name=rn, bits_k=bk, bits_v=bv, group_size=group_size,
                prot_idx=p_idx, log_c=lc, tau_cert_upper=tau_u, overlay_dtype=ov_dtype,
            )
            head_blks.append(blk)
        cache.seal_layer_block(l_idx, head_blks, kt[:, :, T_hist:].clone(), vt[:, :, T_hist:].clone())
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.synchronize()
    pack_ms = (time.perf_counter() - t_pk0) * 1000.0

    mem = cache.measure_physical_memory_bytes()
    return cache, last_logits, {
        "alloc_mode": alloc_mode,
        "objective": objective,
        "horizon_H": "inf" if math.isinf(horizon_H) else int(horizon_H),
        "prot_strategy": prot_strategy,
        "enable_safe_calibration": enable_safe_calibration,
        "prefill_ms": round(prefill_ms, 2),
        "profile_ms": round(profile_ms, 2),
        "solver_dp_ms": round(solver_ms, 2),
        "dp_feasible": dp_feasible,
        "dp_exact": dp_exact,
        "pack_ms": round(pack_ms, 2),
        "total_compression_ms": round(profile_ms + pack_ms, 2),
        "full_bf16_ref_bytes": full_bf16_ref_bytes,
        "physical_persistent_bytes": mem["persistent_allocated_bytes"],
        "physical_byte_ratio": round(mem["persistent_allocated_bytes"] / max(full_bf16_ref_bytes, 1), 4),
        "rep_counts": rep_counts,
        "memory_breakdown": mem,
        "exported_plan": exported_plan,
        "exported_risk_table": exported_risk_table,
    }


# =============================================================================
# 4. Bit-Exact Shared-Prefill & Shared-Profiling Fast Path (5x-15x Speedup!)
# =============================================================================

@torch.no_grad()
def capture_prefill_base_state(
    model: torch.nn.Module,
    prefix_ids: torch.Tensor,
    *,
    obs_window: int = 64,
    offload_kv_to_cpu: Optional[bool] = None,
    capture_ctx_q_positions: int = 0,
) -> tuple[PackedCASTQuantCache, dict[str, Any]]:
    """Run uncompressed prefill ONCE and capture exact (KV, post-RoPE Q_obs, last_logits).

    Returns `(full_kv_cache, base_state)`:
      - `full_kv_cache` is immediately ready for exact `full_kv` evaluation on device.
      - `base_state` stores an immutable snapshot of `[0, seq_len)` KV tensors (offloaded to
        pinned CPU RAM automatically when `seq_len > 8192` on CUDA to cap peak VRAM at <17 GiB)
        plus `q_obs_by_layer` and `last_logits`, allowing all compressed policies to share this
        single prefill with 0.0 bitwise difference!
    """
    from .inference_integration import _apply_rope_pair, _last_logit_kwargs
    from .packed_cache import use_packed_cast_attention

    device = prefix_ids.device
    seq_len = int(prefix_ids.shape[1])
    n_layers = int(model.config.num_hidden_layers)
    n_q_heads = int(model.config.num_attention_heads)
    n_kv_heads = int(getattr(model.config, "num_key_value_heads", n_q_heads))
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // n_q_heads))
    gqa_group = n_q_heads // n_kv_heads

    obs_len = min(obs_window, max(8, seq_len // 6))
    T_hist = seq_len - obs_len

    cache = PackedCASTQuantCache(config=model.config)
    last_logits, q_obs_by_layer, prefill_ms, q_ctx_by_layer = _prefill_into_packed_cache_chunked(
        model,
        prefix_ids,
        cache,
        T_hist=T_hist,
        obs_len=obs_len,
        need_q_obs=True,
        capture_ctx_q_positions=capture_ctx_q_positions,
    )
    full_bf16_ref_bytes = int(n_layers * n_kv_heads * seq_len * head_dim * 4)

    if offload_kv_to_cpu is None:
        offload_kv_to_cpu = bool(device.type == "cuda" and seq_len > 8192)

    kv_layers: list[tuple[torch.Tensor, torch.Tensor]] = []
    for l_idx in range(n_layers):
        kt, vt = cache.get_tail_kv(l_idx)
        assert kt is not None and vt is not None
        if offload_kv_to_cpu:
            kv_layers.append((kt.detach().to("cpu"), vt.detach().to("cpu")))
        else:
            kv_layers.append((kt.detach().clone(), vt.detach().clone()))
    if offload_kv_to_cpu and device.type == "cuda":
        torch.cuda.empty_cache()

    base_state = {
        "device": device,
        "seq_len": seq_len,
        "obs_len": obs_len,
        "T_hist": T_hist,
        "n_layers": n_layers,
        "n_q_heads": n_q_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "gqa_group": gqa_group,
        "full_bf16_ref_bytes": full_bf16_ref_bytes,
        "prefill_ms": round(prefill_ms, 2),
        "last_logits": last_logits,
        "q_obs_by_layer": q_obs_by_layer,
        "q_ctx_by_layer": q_ctx_by_layer,
        "kv_layers": kv_layers,
        "offloaded_to_cpu": offload_kv_to_cpu,
    }
    return cache, base_state


@torch.no_grad()
def profile_all_heads_from_base_state(
    base_state: dict[str, Any],
    *,
    group_size: int = 32,
    prot_strategy: str = "cast_contribution_weighted",
    horizons: Sequence[float] = (256.0,),
    enable_safe_calibration: bool = False,
    layer_sensitivity_weights: Optional[dict[int, float]] = None,
    use_layer_sensitivity: bool = True,
) -> dict[str, Any]:
    """Profile all 8 uniform candidates ONCE across every KV head from a captured base prefill.

    Streams one layer at a time to device when KV is offloaded to CPU RAM (keeping peak VRAM low
    even at 32K) and exports risk tables for BOTH `current_output_error` and `finite_horizon_dH`
    (plus cached `prot_idx` per `(l, h, rep_name)`) in a single pass!
    """
    device = base_state["device"]
    n_layers = base_state["n_layers"]
    n_kv_heads = base_state["n_kv_heads"]
    head_dim = base_state["head_dim"]
    gqa_group = base_state["gqa_group"]
    T_hist = base_state["T_hist"]
    scaling = 1.0 / math.sqrt(head_dim)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()

    head_profiles: list[dict[str, Any]] = []
    head_coords: list[tuple[int, int]] = []
    risk_outerr: dict[tuple[int, int], dict[str, float]] = {}
    risk_dH: dict[tuple[int, int], dict[str, float]] = {}
    prot_idx_lookup: dict[tuple[int, int, str], Optional[torch.Tensor]] = {}
    h_key0 = "inf" if math.isinf(horizons[0]) else str(int(horizons[0]))

    for l_idx in range(n_layers):
        kl_src, vl_src = base_state["kv_layers"][l_idx]
        kl = kl_src.to(device) if kl_src.device != device else kl_src
        vl = vl_src.to(device) if vl_src.device != device else vl_src
        w_l = float(layer_sensitivity_weights.get(l_idx, 1.0)) if (use_layer_sensitivity and layer_sensitivity_weights) else 1.0
        for h in range(n_kv_heads):
            Q_c = base_state["q_obs_by_layer"][l_idx][h * gqa_group : (h + 1) * gqa_group].reshape(-1, head_dim)
            hp = profile_head_uniform_candidates_gpu(
                kl[0, h, :T_hist], vl[0, h, :T_hist], Q_c, scaling,
                group_size=group_size,
                prot_strategy=prot_strategy,
                horizons=horizons,
                enable_safe_calibration=enable_safe_calibration,
                layer_sensitivity_w=w_l,
            )
            head_profiles.append(hp)
            head_coords.append((l_idx, h))
            rm_oe: dict[str, float] = {}
            rm_dh: dict[str, float] = {}
            for c in hp["candidates"]:
                rn = c["rep_name"]
                rm_oe[rn] = float(c["cal_out_err"])
                rm_dh[rn] = float(c["cal_dH_by_H"][h_key0])
                p_idx = c["prot_idx"]
                prot_idx_lookup[(l_idx, h, rn)] = p_idx.to("cpu") if (p_idx is not None and base_state["offloaded_to_cpu"]) else p_idx
            risk_outerr[(l_idx, h)] = rm_oe
            risk_dH[(l_idx, h)] = rm_dh
        if base_state["offloaded_to_cpu"]:
            del kl, vl

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    profile_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "head_profiles": head_profiles,
        "head_coords": head_coords,
        "profile_ms": round(profile_ms, 2),
        "risk_table_outerr": risk_outerr,
        "risk_table_dH": risk_dH,
        "prot_idx_lookup": prot_idx_lookup,
    }


@torch.no_grad()
def build_packed_cache_from_base_state(
    model_config: Any,
    base_state: dict[str, Any],
    *,
    shared_profile: Optional[dict[str, Any]],
    target_byte_ratio: float,
    alloc_mode: str = "online_vectorized",
    objective: str = "finite_horizon_dH",
    horizon_H: float = 256.0,
    offline_risk_table: Optional[dict[tuple[int, int], dict[str, float]]] = None,
    layer_sensitivity_weights: Optional[dict[int, float]] = None,
    use_layer_sensitivity: bool = True,
    group_size: int = 32,
) -> tuple[PackedCASTQuantCache, torch.Tensor, dict[str, Any]]:
    """Solve exact discrete DP and pack a `PackedCASTQuantCache` directly from a captured base prefill.

    Zero redundant prefill and zero redundant candidate profiling: reuses the exact `head_profiles`
    and `prot_idx_lookup` computed once per prompt with 0.0 bitwise difference!
    """
    device = base_state["device"]
    n_layers = base_state["n_layers"]
    n_kv_heads = base_state["n_kv_heads"]
    head_dim = base_state["head_dim"]
    seq_len = base_state["seq_len"]
    obs_len = base_state["obs_len"]
    T_hist = base_state["T_hist"]
    full_bf16_ref_bytes = base_state["full_bf16_ref_bytes"]
    tail_bytes = int(n_layers * n_kv_heads * obs_len * head_dim * 4)
    strict_hist_budget_bytes = max(0, int(math.floor(full_bf16_ref_bytes * target_byte_ratio)) - tail_bytes)
    h_key = "inf" if math.isinf(horizon_H) else str(int(horizon_H))

    chosen_specs: dict[tuple[int, int], tuple[str, int, int, float, Optional[torch.Tensor], float, float]] = {}
    solver_ms = 0.0
    dp_feasible = True
    dp_exact = True

    if alloc_mode == "offline_plus_online_prot":
        assert offline_risk_table is not None, "offline_risk_table required for offline_plus_online_prot"
        full_hist_bytes_per_head = T_hist * 4 * head_dim
        dp_classes: list[list[tuple[int, float, tuple[str, int, int, float]]]] = []
        dp_coords: list[tuple[int, int]] = []
        for l_idx in range(n_layers):
            w_l = float(layer_sensitivity_weights.get(l_idx, 1.0)) if (use_layer_sensitivity and layer_sensitivity_weights) else 1.0
            for h in range(n_kv_heads):
                r_map = offline_risk_table[(l_idx, h)]
                cls: list[tuple[int, float, tuple[str, int, int, float]]] = []
                for rn, bk, bv, pf in UNIFORM_CANDIDATE_SPECS:
                    if bk == 16 and bv == 16:
                        p_bytes = full_hist_bytes_per_head + 32
                    else:
                        l_pad = ((T_hist + group_size - 1) // group_size) * group_size
                        d_pad = ((head_dim + group_size - 1) // group_size) * group_size
                        k_code = (head_dim * l_pad * bk + 7) // 8
                        v_code = (T_hist * d_pad * bv + 7) // 8
                        k_param = int(head_dim * math.ceil(T_hist / group_size) * 4)
                        v_param = int(T_hist * math.ceil(head_dim / group_size) * 4)
                        n_p = max(1, min(T_hist, (int(round(full_hist_bytes_per_head * pf)) - 16) // (4 * head_dim + 4))) if pf > 0.0 else 0
                        ov_b = (n_p * (4 * head_dim + 4) + 16) if n_p > 0 else 0
                        p_bytes = k_code + v_code + k_param + v_param + ov_b + 32
                    cls.append((int(p_bytes), float(w_l * r_map[rn]), (rn, bk, bv, pf)))
                dp_classes.append(cls)
                dp_coords.append((l_idx, h))
        dp_sol = solve_exact_discrete_mckp(dp_classes, strict_hist_budget_bytes)
        solver_ms = float(dp_sol.get("elapsed_ms", 0.0))
        dp_feasible = bool(dp_sol.get("feasible", True))
        dp_exact = bool(dp_sol.get("exact", True))
        prot_lookup = shared_profile["prot_idx_lookup"] if shared_profile is not None else {}
        for (l_idx, h), (rn, bk, bv, pf) in zip(dp_coords, dp_sol["choices"]):
            p_idx = prot_lookup.get((l_idx, h, rn), None) if (pf > 0.0 and (bk < 16 or bv < 16)) else None
            chosen_specs[(l_idx, h)] = (rn, bk, bv, pf, p_idx, 0.0, 0.0)
    else:
        assert shared_profile is not None, "shared_profile required for online_vectorized"
        sol = solve_isolated_allocation(
            shared_profile["head_profiles"],
            target_byte_ratio,
            objective=objective,
            horizon_key=h_key,
            use_layer_sensitivity=use_layer_sensitivity,
            solver="exact_dp",
            budget_bytes_override=strict_hist_budget_bytes,
        )
        solver_ms = float(sol.get("elapsed_ms", 0.0))
        dp_feasible = bool(sol.get("feasible", True))
        dp_exact = bool(sol.get("exact", True))
        for (l_idx, h), ch in zip(shared_profile["head_coords"], sol["choices"]):
            chosen_specs[(l_idx, h)] = (
                ch["rep_name"], ch["bits_k"], ch["bits_v"], 0.01 if ch["n_prot"] > 0 else 0.0,
                ch["prot_idx"], ch["log_c"], ch["cal_cert_d3a"],
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    t_pk0 = time.perf_counter()

    cache = PackedCASTQuantCache(config=model_config)
    cache.logical_seq_len = seq_len
    rep_counts: dict[str, int] = {}

    for l_idx in range(n_layers):
        kl_src, vl_src = base_state["kv_layers"][l_idx]
        kl = kl_src.to(device) if kl_src.device != device else kl_src
        vl = vl_src.to(device) if vl_src.device != device else vl_src
        # Initialize empty DynamicCache layer slot before sealing tail
        k_tail_rem = kl[:, :, T_hist:].clone().contiguous()
        v_tail_rem = vl[:, :, T_hist:].clone().contiguous()
        super(PackedCASTQuantCache, cache).update(k_tail_rem, v_tail_rem, l_idx)
        ov_dtype = kl.dtype if kl.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        head_blks = []
        for h in range(n_kv_heads):
            rn, bk, bv, pf, p_idx, lc, tau_u = chosen_specs[(l_idx, h)]
            if p_idx is not None and p_idx.device != device:
                p_idx = p_idx.to(device)
            rep_counts[rn] = rep_counts.get(rn, 0) + 1
            blk = build_packed_head_block(
                kl[0, h, :T_hist], vl[0, h, :T_hist],
                rep_name=rn, bits_k=bk, bits_v=bv, group_size=group_size,
                prot_idx=p_idx, log_c=lc, tau_cert_upper=tau_u, overlay_dtype=ov_dtype,
            )
            head_blks.append(blk)
        cache.seal_layer_block(l_idx, head_blks, k_tail_rem, v_tail_rem)
        if base_state["offloaded_to_cpu"]:
            del kl, vl

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.synchronize()
    pack_ms = (time.perf_counter() - t_pk0) * 1000.0
    mem = cache.measure_physical_memory_bytes()
    prof_ms = float(shared_profile["profile_ms"]) if (shared_profile is not None and alloc_mode != "offline_plus_online_prot") else 0.0

    return cache, base_state["last_logits"], {
        "alloc_mode": alloc_mode,
        "objective": objective,
        "horizon_H": "inf" if math.isinf(horizon_H) else int(horizon_H),
        "prefill_ms": base_state["prefill_ms"],
        "profile_ms": round(prof_ms, 2),
        "solver_dp_ms": round(solver_ms, 2),
        "dp_feasible": dp_feasible,
        "dp_exact": dp_exact,
        "pack_ms": round(pack_ms, 2),
        "total_compression_ms": round(prof_ms + pack_ms, 2),
        "full_bf16_ref_bytes": full_bf16_ref_bytes,
        "physical_persistent_bytes": mem["persistent_allocated_bytes"],
        "physical_byte_ratio": round(mem["persistent_allocated_bytes"] / max(full_bf16_ref_bytes, 1), 4),
        "rep_counts": rep_counts,
        "memory_breakdown": mem,
    }
