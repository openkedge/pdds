"""Pass 2 Section D: CAST-Quant — Positive-Lift Quantization Certificates, Packed Storage,
Block-Shared Residual Correction c_B, and Mixed-Precision Residual Protection.

Provides:
  1. Real uint8 bit-packed grouped affine quantization (2-bit, 3-bit, 4-bit) following KIVI
     (per-channel keys along sequence axis, per-token values along head_dim) with explicit
     BF16 residual window + complete physical & temporary dequantization buffer byte accounting.
  2. Exact Theorem D1 positive-lift certificate:
        tau(S, S_hat) <= sup_{q, j} |q^T (k_j - k_hat_j)| + log(1 + nu / M),
     with explicit admissibility projection onto ball radius M.
  3. Residual spectral & shared-mean diagnostics (measuring before assuming low-rank structure!).
  4. Block-shared key-residual correction c_B:
        S_hat_B^{corr}(q) = exp(q^T c_B) S_hat_B(q)
     fitted either via mean key residual c_B = mean(k_j - k_hat_j) or query-aligned ridge LS on Q_cal.
  5. Mixed-precision residual protection (protecting top-p highest residual/heavy tokens in BF16)
     and asymmetric K4V2 mixed precision.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Literal, Optional
import numpy as np

from .calibrate import (
    calibrate_minimax_log_partition,
    calibrate_safe_conservative,
    exact_thompson_distance,
)


@dataclass
class QuantByteBreakdown:
    """Complete physical storage and transient buffer accounting (in bytes)."""

    packed_code_bytes: int = 0
    quant_param_bytes: int = 0        # fp16 scale + zero-point per group
    weight_bytes: int = 0             # per-slot or per-head log weights
    index_bytes: int = 0              # uint32 logical positions / protected indices
    padding_bytes: int = 0            # group-alignment padding overhead
    residual_window_bytes: int = 0    # exact BF16 recent / protected residual tokens
    correction_param_bytes: int = 0   # block-shared c_B or scalar log_c bytes
    metadata_bytes: int = 0           # headers, block boundaries, bit-widths
    temp_dequant_buffer_bytes: int = 0  # transient buffer to dequantize 1 chunk/head

    @property
    def persistent_bytes(self) -> int:
        return (
            self.packed_code_bytes
            + self.quant_param_bytes
            + self.weight_bytes
            + self.index_bytes
            + self.padding_bytes
            + self.residual_window_bytes
            + self.correction_param_bytes
            + self.metadata_bytes
        )

    @property
    def peak_bytes(self) -> int:
        return self.persistent_bytes + self.temp_dequant_buffer_bytes

    def to_dict(self) -> dict[str, int]:
        d = asdict(self)
        d["persistent_bytes"] = self.persistent_bytes
        d["peak_bytes"] = self.peak_bytes
        return d


@dataclass
class PackedQuantTensor:
    """Actual bit-packed uint8 quantized matrix with FP16 group scales & zero-points."""

    packed_codes: np.ndarray    # uint8 packed storage
    scales: np.ndarray          # float16 [n_rows, n_groups]
    zeros: np.ndarray           # float16 [n_rows, n_groups]
    orig_shape: tuple[int, int]
    bits: int
    axis: int                   # 0 = per-channel (along seq len), 1 = per-token (along head_dim)
    group_size: int
    padded_cols: int

    def byte_counts(self, dequant_chunk_rows: int = 256) -> tuple[int, int, int, int]:
        """Return (packed_code_bytes, quant_param_bytes, padding_bytes, temp_dequant_bytes)."""
        packed_b = int(self.packed_codes.nbytes)
        param_b = int(self.scales.nbytes + self.zeros.nbytes)
        n_rows = self.orig_shape[1] if self.axis == 0 else self.orig_shape[0]
        orig_cols = self.orig_shape[0] if self.axis == 0 else self.orig_shape[1]
        pad_elems = max(0, (self.padded_cols - orig_cols) * n_rows)
        pad_b = int(math.ceil(pad_elems * self.bits / 8))
        # Transient fp16/bf16 dequant buffer (one chunk of tokens x head_dim x 2 bytes)
        chunk_t = min(self.orig_shape[0], dequant_chunk_rows)
        temp_b = int(chunk_t * self.orig_shape[1] * 2)
        return packed_b, param_b, pad_b, temp_b


def pack_quantized_matrix(
    X: np.ndarray,
    bits: int,
    axis: int,
    group_size: int = 32,
) -> PackedQuantTensor:
    """Faithfully quantize and bit-pack a 2D matrix into uint8 codes + fp16 scales/zeros."""
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"Unsupported bit width {bits}; expected one of (2, 3, 4, 8).")
    qmax = (1 << bits) - 1
    X_work = np.ascontiguousarray(X.T if axis == 0 else X, dtype=np.float32)
    n_rows, n_cols = X_work.shape
    n_groups = max(1, math.ceil(n_cols / group_size))
    padded_cols = n_groups * group_size

    if padded_cols > n_cols:
        pad = np.repeat(X_work[:, -1:], padded_cols - n_cols, axis=1)
        X_pad = np.concatenate([X_work, pad], axis=1)
    else:
        X_pad = X_work

    X_grp = X_pad.reshape(n_rows, n_groups, group_size)
    mn = np.min(X_grp, axis=2)  # [n_rows, n_groups]
    mx = np.max(X_grp, axis=2)
    scale_f32 = np.maximum((mx - mn) / float(qmax), 1e-8)
    # Quantize scale & zero-point in fp16 (faithful hardware storage!)
    scales_f16 = scale_f32.astype(np.float16)
    zeros_f16 = mn.astype(np.float16)
    sc_eff = np.maximum(scales_f16.astype(np.float32), 1e-7)[:, :, None]
    zp_eff = zeros_f16.astype(np.float32)[:, :, None]

    q_int = np.clip(np.round((X_grp - zp_eff) / sc_eff), 0, qmax).astype(np.uint8).reshape(n_rows, padded_cols)

    # Bit-pack into uint8 storage
    if bits == 8:
        packed = q_int.copy()
    elif bits == 4:
        # 2 codes per byte
        if padded_cols % 2 != 0:
            q_int = np.pad(q_int, ((0, 0), (0, 1)), mode="constant")
        packed = (q_int[:, 0::2] & 0x0F) | ((q_int[:, 1::2] & 0x0F) << 4)
    elif bits == 2:
        # 4 codes per byte
        rem = padded_cols % 4
        if rem != 0:
            q_int = np.pad(q_int, ((0, 0), (0, 4 - rem)), mode="constant")
        packed = (
            (q_int[:, 0::4] & 0x03)
            | ((q_int[:, 1::4] & 0x03) << 2)
            | ((q_int[:, 2::4] & 0x03) << 4)
            | ((q_int[:, 3::4] & 0x03) << 6)
        )
    else:  # bits == 3: pack 8 codes into 3 bytes (24 bits)
        rem = padded_cols % 8
        if rem != 0:
            q_int = np.pad(q_int, ((0, 0), (0, 8 - rem)), mode="constant")
        g8 = q_int.reshape(n_rows, -1, 8).astype(np.uint32)
        word24 = (
            (g8[:, :, 0])
            | (g8[:, :, 1] << 3)
            | (g8[:, :, 2] << 6)
            | (g8[:, :, 3] << 9)
            | (g8[:, :, 4] << 12)
            | (g8[:, :, 5] << 15)
            | (g8[:, :, 6] << 18)
            | (g8[:, :, 7] << 21)
        )
        b0 = (word24 & 0xFF).astype(np.uint8)
        b1 = ((word24 >> 8) & 0xFF).astype(np.uint8)
        b2 = ((word24 >> 16) & 0xFF).astype(np.uint8)
        packed = np.stack([b0, b1, b2], axis=-1).reshape(n_rows, -1)

    return PackedQuantTensor(
        packed_codes=np.ascontiguousarray(packed),
        scales=scales_f16,
        zeros=zeros_f16,
        orig_shape=(int(X.shape[0]), int(X.shape[1])),
        bits=bits,
        axis=axis,
        group_size=group_size,
        padded_cols=padded_cols,
    )


def unpack_quantized_matrix(pkt: PackedQuantTensor) -> np.ndarray:
    """Dequantize a PackedQuantTensor back to float64 of orig_shape."""
    n_rows = pkt.orig_shape[1] if pkt.axis == 0 else pkt.orig_shape[0]
    orig_cols = pkt.orig_shape[0] if pkt.axis == 0 else pkt.orig_shape[1]
    p = pkt.packed_codes
    if pkt.bits == 8:
        q = p
    elif pkt.bits == 4:
        q = np.empty((n_rows, p.shape[1] * 2), dtype=np.uint8)
        q[:, 0::2] = p & 0x0F
        q[:, 1::2] = (p >> 4) & 0x0F
    elif pkt.bits == 2:
        q = np.empty((n_rows, p.shape[1] * 4), dtype=np.uint8)
        q[:, 0::4] = p & 0x03
        q[:, 1::4] = (p >> 2) & 0x03
        q[:, 2::4] = (p >> 4) & 0x03
        q[:, 3::4] = (p >> 6) & 0x03
    else:  # 3-bit
        p3 = p.reshape(n_rows, -1, 3).astype(np.uint32)
        w24 = p3[:, :, 0] | (p3[:, :, 1] << 8) | (p3[:, :, 2] << 16)
        q = np.stack([(w24 >> (3 * k)) & 0x07 for k in range(8)], axis=-1).astype(np.uint8).reshape(n_rows, -1)

    q = q[:, : pkt.padded_cols].reshape(n_rows, -1, pkt.group_size).astype(np.float64)
    sc = pkt.scales.astype(np.float64)[:, :, None]
    zp = pkt.zeros.astype(np.float64)[:, :, None]
    X_rec = (zp + q * sc).reshape(n_rows, pkt.padded_cols)[:, :orig_cols]
    return X_rec.T if pkt.axis == 0 else X_rec


def project_admissible_values(V_hat: np.ndarray, M: float) -> np.ndarray:
    """Non-expansive projection onto B_2(0, M) preserving admissibility ||v_hat||_2 <= M."""
    norms = np.linalg.norm(V_hat, axis=1, keepdims=True)
    return np.where(norms > M, V_hat * (M / np.maximum(norms, 1e-12)), V_hat)


# =============================================================================
# Theorem D1: Positive-Lift Certificate & Residual Structure Diagnostics
# =============================================================================

def compute_cast_quant_certificate(
    Q: np.ndarray,
    K_orig: np.ndarray,
    V_orig: np.ndarray,
    K_hat: np.ndarray,
    V_hat: np.ndarray,
    scaling: float,
    *,
    M: Optional[float] = None,
    c_block_per_token: Optional[np.ndarray] = None,
) -> dict[str, float]:
    """Compute exact Theorem D1 positive-lift certificate and compare against actual Thompson tau.

    Theorem D1:
        tau(S, S_hat) <= sup_{q, j} |q^T (k_j - k_hat_j - c_B(j))| * scaling + log(1 + nu / M),
    where nu = max_j ||v_j - v_hat_j||_2 and both V_orig, V_hat lie in B_2(0, M).
    """
    Q64 = Q.astype(np.float64, copy=False)
    K64 = K_orig.astype(np.float64, copy=False)
    V64 = V_orig.astype(np.float64, copy=False)
    Kh64 = K_hat.astype(np.float64, copy=False)
    Vh64 = V_hat.astype(np.float64, copy=False)

    M_orig = float(np.max(np.linalg.norm(V64, axis=1)))
    M_hat = float(np.max(np.linalg.norm(Vh64, axis=1)))
    M_eff = max(M_orig, M_hat, float(M) if M is not None else 0.0, 1e-12)

    R_k = K64 - Kh64
    if c_block_per_token is not None:
        R_k = R_k - c_block_per_token.astype(np.float64, copy=False)

    # Chunked sup_{q, j} |q^T r_j * scaling|
    delta_K = 0.0
    p95_list = []
    for q0 in range(0, Q64.shape[0], 128):
        S_res = np.abs((Q64[q0 : q0 + 128] @ R_k.T) * scaling)
        delta_K = max(delta_K, float(np.max(S_res)))
        p95_list.append(float(np.quantile(S_res, 0.95)))

    nu = float(np.max(np.linalg.norm(V64 - Vh64, axis=1)))
    nu_mean = float(np.mean(np.linalg.norm(V64 - Vh64, axis=1)))
    val_term = math.log1p(nu / M_eff)
    tau_cert = delta_K + val_term

    # Compute exact actual Thompson distance on Q for tightness comparison
    K_eff = Kh64 if c_block_per_token is None else (Kh64 + c_block_per_token)
    S_t = (Q64 @ K64.T) * scaling
    m_t = np.max(S_t, axis=1, keepdims=True)
    W_t = np.exp(S_t - m_t)
    D_t = np.maximum(np.sum(W_t, axis=1), 1e-300)
    F_t = (W_t @ V64) / D_t[:, None]
    lD_t = m_t[:, 0] + np.log(D_t)

    S_h = (Q64 @ K_eff.T) * scaling
    m_h = np.max(S_h, axis=1, keepdims=True)
    W_h = np.exp(S_h - m_h)
    D_h = np.maximum(np.sum(W_h, axis=1), 1e-300)
    F_h = (W_h @ Vh64) / D_h[:, None]
    lD_h = m_h[:, 0] + np.log(D_h)

    tau_actual = float(np.max(exact_thompson_distance(F_t, lD_t, F_h, lD_h, M_eff)))
    lse_err_max = float(np.max(np.abs(lD_t - lD_h)))
    out_err_mean = float(np.mean(np.linalg.norm(F_t - F_h, axis=1)))

    return {
        "M_eff": M_eff,
        "delta_K_max": delta_K,
        "delta_K_p95": float(np.mean(p95_list)) if p95_list else 0.0,
        "nu_max": nu,
        "nu_mean": nu_mean,
        "val_log_term": val_term,
        "tau_cert_upper": tau_cert,
        "tau_actual_exact": tau_actual,
        "cert_valid": bool(tau_actual <= tau_cert + 1e-9),
        "cert_slack_ratio": float(tau_cert / max(tau_actual, 1e-12)),
        "lse_err_max": lse_err_max,
        "out_err_mean": out_err_mean,
    }


def diagnose_quantization_residual_structure(
    K_orig: np.ndarray,
    K_hat: np.ndarray,
    block_size: int = 64,
) -> dict[str, float]:
    """Empirically measure whether key quantization residuals R = K - K_hat have shared low-D structure.

    NEVER assumes residual correlation before measuring! Reports:
      - `global_mean_energy_frac`: ||mean(R)||^2 / mean(||r_j||^2) (null isotropic expectation ~ 1/L)
      - `block_mean_energy_frac`: mean_B (||mean_B(R)||^2 / mean_B(||r_j||^2)) (null ~ 1/|B|)
      - `block_mean_excess_ratio`: block_mean_energy_frac / (1 / block_size) (~1.0 = isotropic noise!)
      - `svd_top1_energy_frac`, `svd_top4_energy_frac`, `svd_90_dim`: residual SVD concentration.
    """
    R = (K_orig - K_hat).astype(np.float64, copy=False)
    L, d_k = R.shape
    row_e = np.sum(R * R, axis=1)
    mean_row_e = float(np.mean(row_e)) + 1e-18
    global_mean_e = float(np.sum(np.mean(R, axis=0) ** 2))
    global_frac = global_mean_e / mean_row_e

    blk_fracs = []
    for b0 in range(0, L, block_size):
        Rb = R[b0 : min(L, b0 + block_size)]
        if Rb.shape[0] < 2:
            continue
        be = float(np.mean(np.sum(Rb * Rb, axis=1))) + 1e-18
        bm = float(np.sum(np.mean(Rb, axis=0) ** 2))
        blk_fracs.append(bm / be)
    blk_frac = float(np.mean(blk_fracs)) if blk_fracs else global_frac

    s = np.linalg.svd(R, compute_uv=False)
    s2 = s * s
    tot = float(np.sum(s2)) + 1e-18
    cum = np.cumsum(s2) / tot
    return {
        "n_tokens": int(L),
        "d_k": int(d_k),
        "block_size": int(block_size),
        "residual_rms_norm": math.sqrt(mean_row_e),
        "global_mean_energy_frac": global_frac,
        "block_mean_energy_frac": blk_frac,
        "null_isotropic_block_frac": 1.0 / max(1, min(block_size, L)),
        "block_mean_excess_ratio": blk_frac * max(1, min(block_size, L)),
        "svd_top1_energy_frac": float(cum[0]) if cum.size else 0.0,
        "svd_top4_energy_frac": float(cum[min(3, cum.size - 1)]) if cum.size else 0.0,
        "svd_90_dim": int(np.searchsorted(cum, 0.90) + 1) if cum.size else 0,
    }


def fit_block_shared_residual_cB(
    K_orig: np.ndarray,
    K_hat: np.ndarray,
    Q_cal: np.ndarray,
    scaling: float,
    *,
    block_size: int = 64,
    mode: Literal["mean_residual", "query_lse_ridge"] = "query_lse_ridge",
    ridge: float = 1e-1,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fit block-shared key-residual correction vectors c_B in R^{d_k} per block.

    - `mean_residual`: c_B = mean_{j in B} (k_j - k_hat_j) (zero query cost, pure key bias).
    - `query_lse_ridge`: fits c_B via ridge LS minimizing sum_{q in Q_cal} (q^T c_B * scaling - delta_logD_B(q))^2
      so exp(q^T c_B * scaling) * D_hat_B(q) matches exact block partition mass D_B(q) on Q_cal!

    Returns:
      - `c_blocks`: [n_blocks, d_k] float16-quantized correction vectors (honest stored precision!)
      - `c_per_token`: [L, d_k] expanded per-token correction for evaluation
      - `correction_bytes`: exact FP16 storage bytes (n_blocks * d_k * 2)
    """
    L, d_k = K_orig.shape
    Q64 = Q_cal.astype(np.float64, copy=False)
    Qs = Q64 * scaling  # [n_cal, d_k]
    n_blocks = max(1, math.ceil(L / block_size))
    c_blocks = np.zeros((n_blocks, d_k), dtype=np.float64)
    c_per_token = np.zeros((L, d_k), dtype=np.float64)

    if mode == "query_lse_ridge" and Qs.shape[0] > 0:
        QtQ = Qs.T @ Qs + float(ridge) * np.eye(d_k)

    for bi in range(n_blocks):
        b0 = bi * block_size
        b1 = min(L, b0 + block_size)
        Kb = K_orig[b0:b1].astype(np.float64, copy=False)
        Khb = K_hat[b0:b1].astype(np.float64, copy=False)
        if mode == "mean_residual" or Qs.shape[0] == 0:
            cb = np.mean(Kb - Khb, axis=0)
        else:
            # Target: delta_logD_B(q) = logsumexp(Qs @ Kb.T) - logsumexp(Qs @ Khb.T)
            St = Qs @ Kb.T
            mt = np.max(St, axis=1, keepdims=True)
            lDt = mt[:, 0] + np.log(np.maximum(np.sum(np.exp(St - mt), axis=1), 1e-300))
            Sh = Qs @ Khb.T
            mh = np.max(Sh, axis=1, keepdims=True)
            lDh = mh[:, 0] + np.log(np.maximum(np.sum(np.exp(Sh - mh), axis=1), 1e-300))
            target = np.clip(lDt - lDh, -10.0, 10.0)
            cb = np.linalg.solve(QtQ, Qs.T @ target)
        # Store faithfully in FP16
        cb_f16 = cb.astype(np.float16).astype(np.float64)
        c_blocks[bi] = cb_f16
        c_per_token[b0:b1] = cb_f16[None, :]

    corr_bytes = int(n_blocks * d_k * 2)  # fp16 per block
    return c_blocks, c_per_token, corr_bytes


# =============================================================================
# Head-Level CAST-Quant Feasibility Comparison Suite
# =============================================================================

def eval_quantized_head_metrics(
    Q_test: np.ndarray,
    K_true: np.ndarray,
    V_true: np.ndarray,
    K_hat: np.ndarray,
    V_hat: np.ndarray,
    scaling: float,
    *,
    log_c: float = 0.0,
    log_weights: Optional[np.ndarray] = None,
    F_suf_test: Optional[np.ndarray] = None,
    lse_suf_test: Optional[np.ndarray] = None,
    M: Optional[float] = None,
    H: int = 256,
) -> dict[str, float]:
    """Evaluate current output error, log-partition error, Thompson tau, and suffix error."""
    Q64 = Q_test.astype(np.float64, copy=False)
    Kt = K_true.astype(np.float64, copy=False)
    Vt = V_true.astype(np.float64, copy=False)
    Kh = K_hat.astype(np.float64, copy=False)
    Vh = V_hat.astype(np.float64, copy=False)

    def _att(K_m: np.ndarray, V_m: np.ndarray, lw: Optional[np.ndarray], lc: float):
        S = (Q64 @ K_m.T) * scaling
        if lw is not None:
            S = S + lw[None, :]
        if lc != 0.0:
            S = S + lc
        m = np.max(S, axis=1, keepdims=True)
        W = np.exp(S - m)
        D = np.maximum(np.sum(W, axis=1), 1e-300)
        return (W @ V_m) / D[:, None], m[:, 0] + np.log(D)

    F_t, lD_t = _att(Kt, Vt, None, 0.0)
    F_h, lD_h = _att(Kh, Vh, log_weights, log_c)
    M_eff = max(
        float(np.max(np.linalg.norm(Vt, axis=1))),
        float(np.max(np.linalg.norm(Vh, axis=1))),
        float(M) if M is not None else 0.0,
        1e-12,
    )
    out_err = np.linalg.norm(F_t - F_h, axis=1)
    lse_err = np.abs(lD_t - lD_h)
    tau_arr = exact_thompson_distance(F_t, lD_t, F_h, lD_h, M_eff)
    # Exact finite-horizon d_H (Paper II Lemma 1 continuous-relaxation grid at horizon H)
    S_max_q = np.max((Q64 @ Kt.T) * scaling, axis=1)
    log_smax = math.log(max(H, 1)) + S_max_q
    ls_opt = np.minimum(log_smax, 0.5 * (lD_t + lD_h))
    f2 = np.sum(F_t * F_t, axis=1)
    fh2 = np.sum(F_h * F_h, axis=1)
    ffh = np.sum(F_t * F_h, axis=1)
    dH_arr = out_err.copy()
    for ls_cand in (log_smax, ls_opt, ls_opt - 0.5):
        at_c = 1.0 / (1.0 + np.exp(np.clip(ls_cand - lD_t, -60.0, 60.0)))
        ah_c = 1.0 / (1.0 + np.exp(np.clip(ls_cand - lD_h, -60.0, 60.0)))
        val_c = np.sqrt(np.maximum(0.0, at_c * at_c * f2 + ah_c * ah_c * fh2 - 2.0 * at_c * ah_c * ffh)) + M_eff * np.abs(at_c - ah_c)
        dH_arr = np.maximum(dH_arr, val_c)

    res = {
        "out_err_mean": float(np.mean(out_err)),
        "out_err_p95": float(np.quantile(out_err, 0.95)),
        "lse_err_mean": float(np.mean(lse_err)),
        "lse_err_max": float(np.max(lse_err)),
        "tau_max": float(np.max(tau_arr)),
        "tau_p95": float(np.quantile(tau_arr, 0.95)),
        "dH_mean": float(np.mean(dH_arr)),
    }
    if F_suf_test is not None and lse_suf_test is not None:
        a_t = 1.0 / (1.0 + np.exp(np.clip(lse_suf_test - lD_t, -60.0, 60.0)))
        a_h = 1.0 / (1.0 + np.exp(np.clip(lse_suf_test - lD_h, -60.0, 60.0)))
        Fm_t = a_t[:, None] * F_t + (1.0 - a_t)[:, None] * F_suf_test
        Fm_h = a_h[:, None] * F_h + (1.0 - a_h)[:, None] * F_suf_test
        suf_e = np.linalg.norm(Fm_t - Fm_h, axis=1)
        res["suffix_err_mean"] = float(np.mean(suf_e))
        res["suffix_err_p95"] = float(np.quantile(suf_e, 0.95))
    return res


def compare_cast_quant_methods(
    K_hist: np.ndarray,
    V_hist: np.ndarray,
    Q_cal: np.ndarray,
    Q_test: np.ndarray,
    scaling: float,
    *,
    bits_k: int = 2,
    bits_v: int = 2,
    group_size: int = 32,
    block_size: int = 64,
    residual_window: int = 32,
    F_suf_test: Optional[np.ndarray] = None,
    lse_suf_test: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Compare all four Pass 2 Section D CAST-Quant variants with exact byte & timing accounting:

      1. `uncorrected_quant`: faithful KIVI-style packed quantization (+ recent BF16 residual window).
      2. `scalar_mass_corrected`: adds scalar safe / minimax log-partition mass correction.
      3. `block_cB_mean` & `block_cB_query_ridge`: adds block-shared key-residual correction c_B.
      4. `mixed_precision_residual_prot`: spends the SAME extra bytes as c_B (or target matched budget)
         to keep the highest-residual / highest-attention tokens in exact BF16 instead of storing c_B!
    """
    L, d_k = K_hist.shape
    d_v = V_hist.shape[1]
    full_bf16_bytes = int(L * (d_k + d_v) * 2)
    M_val = float(np.max(np.linalg.norm(V_hist.astype(np.float64), axis=1))) + 1e-12

    # Recent residual window kept in BF16 (as in KIVI)
    r_win = min(residual_window, max(0, L // 8))
    L_q = L - r_win
    K_q_orig, V_q_orig = K_hist[:L_q], V_hist[:L_q]
    K_rec, V_rec = K_hist[L_q:], V_hist[L_q:]

    t0 = time.perf_counter()
    pk_k = pack_quantized_matrix(K_q_orig, bits=bits_k, axis=0, group_size=group_size)
    pk_v = pack_quantized_matrix(V_q_orig, bits=bits_v, axis=1, group_size=group_size)
    K_q_hat = unpack_quantized_matrix(pk_k)
    V_q_hat = project_admissible_values(unpack_quantized_matrix(pk_v), M_val)
    fit_base_ms = (time.perf_counter() - t0) * 1000.0

    K_hat_base = np.vstack([K_q_hat, K_rec]) if r_win > 0 else K_q_hat
    V_hat_base = np.vstack([V_q_hat, V_rec]) if r_win > 0 else V_q_hat

    kb, kpb, kpad, ktmp = pk_k.byte_counts()
    vb, vpb, vpad, vtmp = pk_v.byte_counts()
    base_bd = QuantByteBreakdown(
        packed_code_bytes=kb + vb,
        quant_param_bytes=kpb + vpb,
        padding_bytes=kpad + vpad,
        residual_window_bytes=int(r_win * (d_k + d_v) * 2),
        metadata_bytes=32,
        temp_dequant_buffer_bytes=ktmp + vtmp,
    )

    # Residual structure audit (never assume structure before measuring!)
    res_diag = diagnose_quantization_residual_structure(K_q_orig, K_q_hat, block_size=block_size)

    # 1. Uncorrected quantization
    cert_uncorr = compute_cast_quant_certificate(Q_test, K_hist, V_hist, K_hat_base, V_hat_base, scaling, M=M_val)
    m_uncorr = eval_quantized_head_metrics(
        Q_test, K_hist, V_hist, K_hat_base, V_hat_base, scaling,
        F_suf_test=F_suf_test, lse_suf_test=lse_suf_test, M=M_val,
    )

    # Calibration reference logD on Q_cal
    def _lse(Q_m: np.ndarray, K_m: np.ndarray) -> np.ndarray:
        S = (Q_m.astype(np.float64) @ K_m.astype(np.float64).T) * scaling
        mx = np.max(S, axis=1, keepdims=True)
        return mx[:, 0] + np.log(np.maximum(np.sum(np.exp(S - mx), axis=1), 1e-300))

    lD_cal_true = _lse(Q_cal, K_hist)
    lD_cal_hat = _lse(Q_cal, K_hat_base)

    # 2. Scalar mass correction (both minimax log-partition and safe conservative)
    t1 = time.perf_counter()
    cal_lse = calibrate_minimax_log_partition(lD_cal_true, lD_cal_hat)
    cal_safe = calibrate_safe_conservative(lD_cal_true, lD_cal_hat)
    fit_scalar_ms = fit_base_ms + (time.perf_counter() - t1) * 1000.0

    scalar_bd = QuantByteBreakdown(
        **{k: getattr(base_bd, k) for k in QuantByteBreakdown.__dataclass_fields__}
    )
    scalar_bd.correction_param_bytes = 4  # single fp32 scalar log_c

    m_scalar_lse = eval_quantized_head_metrics(
        Q_test, K_hist, V_hist, K_hat_base, V_hat_base, scaling,
        log_c=cal_lse.log_c, F_suf_test=F_suf_test, lse_suf_test=lse_suf_test, M=M_val,
    )
    m_scalar_safe = eval_quantized_head_metrics(
        Q_test, K_hist, V_hist, K_hat_base, V_hat_base, scaling,
        log_c=cal_safe.log_c, F_suf_test=F_suf_test, lse_suf_test=lse_suf_test, M=M_val,
    )

    # 3a & 3b. Block-shared key-residual correction c_B (mean_residual & query_lse_ridge)
    t2 = time.perf_counter()
    _, c_tok_mean, corr_b_mean = fit_block_shared_residual_cB(
        K_q_orig, K_q_hat, Q_cal, scaling, block_size=block_size, mode="mean_residual"
    )
    fit_cb_mean_ms = fit_base_ms + (time.perf_counter() - t2) * 1000.0
    c_full_mean = np.vstack([c_tok_mean, np.zeros((r_win, d_k))]) if r_win > 0 else c_tok_mean
    cert_cb_mean = compute_cast_quant_certificate(
        Q_test, K_hist, V_hist, K_hat_base, V_hat_base, scaling, M=M_val, c_block_per_token=c_full_mean
    )
    m_cb_mean = eval_quantized_head_metrics(
        Q_test, K_hist, V_hist, K_hat_base + c_full_mean, V_hat_base, scaling,
        F_suf_test=F_suf_test, lse_suf_test=lse_suf_test, M=M_val,
    )

    t3 = time.perf_counter()
    _, c_tok_q, corr_b_q = fit_block_shared_residual_cB(
        K_q_orig, K_q_hat, Q_cal, scaling, block_size=block_size, mode="query_lse_ridge", ridge=1.0
    )
    fit_cb_q_ms = fit_base_ms + (time.perf_counter() - t3) * 1000.0
    c_full_q = np.vstack([c_tok_q, np.zeros((r_win, d_k))]) if r_win > 0 else c_tok_q
    cert_cb_q = compute_cast_quant_certificate(
        Q_test, K_hist, V_hist, K_hat_base, V_hat_base, scaling, M=M_val, c_block_per_token=c_full_q
    )
    m_cb_q = eval_quantized_head_metrics(
        Q_test, K_hist, V_hist, K_hat_base + c_full_q, V_hat_base, scaling,
        F_suf_test=F_suf_test, lse_suf_test=lse_suf_test, M=M_val,
    )

    cb_bd = QuantByteBreakdown(
        **{k: getattr(base_bd, k) for k in QuantByteBreakdown.__dataclass_fields__}
    )
    cb_bd.correction_param_bytes = corr_b_q

    # 4. Mixed-precision residual protection matched to the EXACT extra byte budget of c_B!
    # Also test protecting top 5% tokens by causal residual * attention impact (practical mixed-prec)
    t4 = time.perf_counter()
    # Extra bytes to upgrade 1 token from (bits_k, bits_v) to BF16 (+4 bytes index)
    extra_per_tok_bytes = max(1, int((d_k * (16 - bits_k) + d_v * (16 - bits_v)) / 8 + 4))
    n_prot_matched = max(1, min(L_q, corr_b_q // extra_per_tok_bytes))
    # Causal priority score: key residual score impact on Q_cal weighted by attention on Q_cal
    S_cal = (Q_cal.astype(np.float64) @ K_q_orig.astype(np.float64).T) * scaling
    S_cal -= np.max(S_cal, axis=1, keepdims=True)
    P_cal = np.exp(S_cal)
    P_cal /= np.maximum(np.sum(P_cal, axis=1, keepdims=True), 1e-300)
    tok_res_score = np.max(np.abs((Q_cal.astype(np.float64) @ (K_q_orig - K_q_hat).T) * scaling), axis=0)
    tok_priority = np.mean(P_cal, axis=0) * (1.0 + tok_res_score)
    prot_idx = np.argsort(-tok_priority)[:n_prot_matched]
    K_hat_mp = K_hat_base.copy()
    V_hat_mp = V_hat_base.copy()
    K_hat_mp[prot_idx] = K_q_orig[prot_idx]
    V_hat_mp[prot_idx] = V_q_orig[prot_idx]
    fit_mp_ms = fit_base_ms + (time.perf_counter() - t4) * 1000.0

    mp_bd = QuantByteBreakdown(
        **{k: getattr(base_bd, k) for k in QuantByteBreakdown.__dataclass_fields__}
    )
    mp_bd.residual_window_bytes += int(n_prot_matched * (d_k + d_v) * 2)
    mp_bd.index_bytes += int(n_prot_matched * 4)

    cert_mp = compute_cast_quant_certificate(Q_test, K_hist, V_hist, K_hat_mp, V_hat_mp, scaling, M=M_val)
    m_mp = eval_quantized_head_metrics(
        Q_test, K_hist, V_hist, K_hat_mp, V_hat_mp, scaling,
        F_suf_test=F_suf_test, lse_suf_test=lse_suf_test, M=M_val,
    )

    return {
        "config": {
            "L": L, "d_k": d_k, "d_v": d_v,
            "bits_k": bits_k, "bits_v": bits_v,
            "group_size": group_size, "block_size": block_size, "residual_window": r_win,
            "full_bf16_bytes": full_bf16_bytes,
            "n_prot_matched_to_cB": n_prot_matched,
        },
        "residual_structure": res_diag,
        "methods": {
            "uncorrected_quant": {
                "metrics": m_uncorr, "certificate": cert_uncorr,
                "bytes": base_bd.to_dict(), "byte_ratio": base_bd.persistent_bytes / full_bf16_bytes,
                "fit_ms": round(fit_base_ms, 3),
            },
            "scalar_mass_minimax": {
                "metrics": m_scalar_lse, "log_c": cal_lse.log_c,
                "bytes": scalar_bd.to_dict(), "byte_ratio": scalar_bd.persistent_bytes / full_bf16_bytes,
                "fit_ms": round(fit_scalar_ms, 3),
            },
            "scalar_mass_safe": {
                "metrics": m_scalar_safe, "log_c": cal_safe.log_c,
                "bytes": scalar_bd.to_dict(), "byte_ratio": scalar_bd.persistent_bytes / full_bf16_bytes,
                "fit_ms": round(fit_scalar_ms, 3),
            },
            "block_cB_mean_residual": {
                "metrics": m_cb_mean, "certificate": cert_cb_mean,
                "bytes": cb_bd.to_dict(), "byte_ratio": cb_bd.persistent_bytes / full_bf16_bytes,
                "fit_ms": round(fit_cb_mean_ms, 3),
            },
            "block_cB_query_ridge": {
                "metrics": m_cb_q, "certificate": cert_cb_q,
                "bytes": cb_bd.to_dict(), "byte_ratio": cb_bd.persistent_bytes / full_bf16_bytes,
                "fit_ms": round(fit_cb_q_ms, 3),
            },
            "mixed_precision_residual_prot_matched": {
                "metrics": m_mp, "certificate": cert_mp,
                "bytes": mp_bd.to_dict(), "byte_ratio": mp_bd.persistent_bytes / full_bf16_bytes,
                "fit_ms": round(fit_mp_ms, 3),
            },
        },
    }


# =============================================================================
# Pass 3 (P1): Contribution-Weighted CAST-Quant Certificate & 10-Way Protection
# =============================================================================

def _exact_closed_form_sphere_sup(
    P_weights: np.ndarray,   # [Q, L] softmax probabilities (exact p or decoded p_hat)
    V_mat: np.ndarray,       # [L, d_v] admissible values (exact V or decoded V_hat)
    expm1_t: np.ndarray,     # [Q, L] non-negative (exp(t_j(q)) - 1)
    M: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact closed-form sup_{||u||<=1} sum_j pi_j(q,u) * (exp(t_j(q)) - 1) in O(Q L d_v).

    Returns:
      - `lambda_star`: [Q] exact sphere supremum (Theorem D3a)
      - `ub_tight`:    [Q] economical u-free bound sum_j pi_j^{ub}(q) * (exp(t_j(q)) - 1)
      - `ub_3p`:       [Q] simple scalar bound 3 * sum_j p_j(q) * (exp(t_j(q)) - 1)
    """
    F_q = P_weights @ V_mat                                   # [Q, d_v]
    PW = P_weights * expm1_t                                  # [Q, L]
    mu = np.sum(PW, axis=1)                                   # [Q]
    g_q = PW @ V_mat                                          # [Q, d_v]

    inv_4M2 = 1.0 / max(4.0 * M * M, 1e-24)
    F_norm2 = np.sum(F_q * F_q, axis=1)
    g_norm2 = np.sum(g_q * g_q, axis=1)
    g_dot_F = np.sum(g_q * F_q, axis=1)

    A = np.maximum(1.0 - F_norm2 * inv_4M2, 0.75 - 1e-12)     # >= 3/4 under admissibility
    B = mu - g_dot_F * inv_4M2
    C = mu * mu - g_norm2 * inv_4M2
    disc = np.maximum(0.0, B * B - A * C)
    lambda_star = (B + np.sqrt(disc)) / A

    # Economical u-free upper bound: pi_j^{ub}(q) = p_j(q) * (1 + ||v_j||/(2M)) / (1 - ||F(q)||/(2M))
    v_norms = np.linalg.norm(V_mat, axis=1)                   # [L]
    num_fac = 1.0 + v_norms / max(2.0 * M, 1e-12)             # [L] in [1, 1.5]
    den_fac = np.maximum(1.0 - np.sqrt(F_norm2) / max(2.0 * M, 1e-12), 0.5)  # [Q] in [0.5, 1]
    ub_tight = (PW @ num_fac) / den_fac
    ub_3p = 3.0 * mu
    return lambda_star, ub_tight, ub_3p


def compute_contribution_weighted_certificate(
    Q: np.ndarray,
    K_orig: np.ndarray,
    V_orig: np.ndarray,
    K_hat: np.ndarray,
    V_hat: np.ndarray,
    scaling: float,
    *,
    M: Optional[float] = None,
    protected_idx: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Compute Theorem D3a contribution-weighted CAST-Quant certificates and Prop D3b sandwich bounds.

    Computes:
      - Exact Thompson tau(S, S_hat)
      - Global worst-case Theorem D1 certificate: delta_K + log(1 + nu/M)
      - Exact decoded-weight Theorem D3a certificate: sup_q log(1 + lambda_star_decoded(q))
      - Exact pre-compression-weight Theorem D3a certificate: sup_q log(1 + lambda_star_exact(q))
      - Economical u-free decoded & exact bounds
      - If `protected_idx` is supplied (comparing base quantized -> protected U), computes exact
        Proposition D3b frozen-weight surrogate sandwich check!
    """
    Q64 = Q.astype(np.float64, copy=False)
    K64 = K_orig.astype(np.float64, copy=False)
    V64 = V_orig.astype(np.float64, copy=False)
    Kh64 = K_hat.astype(np.float64, copy=False)
    Vh64 = V_hat.astype(np.float64, copy=False)

    M_eff = max(
        float(np.max(np.linalg.norm(V64, axis=1))),
        float(np.max(np.linalg.norm(Vh64, axis=1))),
        float(M) if M is not None else 0.0,
        1e-12,
    )

    # Softmax probabilities for exact S and quantized S_hat
    S_t = (Q64 @ K64.T) * scaling
    m_t = np.max(S_t, axis=1, keepdims=True)
    W_t = np.exp(S_t - m_t)
    D_t = np.maximum(np.sum(W_t, axis=1), 1e-300)
    P_t = W_t / D_t[:, None]
    F_t = P_t @ V64
    lD_t = m_t[:, 0] + np.log(D_t)

    S_h = (Q64 @ Kh64.T) * scaling
    m_h = np.max(S_h, axis=1, keepdims=True)
    W_h = np.exp(S_h - m_h)
    D_h = np.maximum(np.sum(W_h, axis=1), 1e-300)
    P_h = W_h / D_h[:, None]
    F_h = P_h @ Vh64
    lD_h = m_h[:, 0] + np.log(D_h)

    # Per-atom t_j(q) = |q^T (k_j - k_hat_j)| * scaling + log(1 + ||v_j - v_hat_j|| / M)
    dK_abs = np.abs(S_t - S_h)                                # [Q, L]
    v_res = np.linalg.norm(V64 - Vh64, axis=1)                # [L]
    val_log = np.log1p(v_res / M_eff)                         # [L]
    t_mat = dK_abs + val_log[None, :]                         # [Q, L]
    expm1_t = np.expm1(np.minimum(t_mat, 50.0))               # [Q, L]

    # Exact closed-form Theorem D3a bounds (both decoded-weight and exact-weight)
    lam_dec, ub_dec_tight, ub_dec_3p = _exact_closed_form_sphere_sup(P_h, Vh64, expm1_t, M_eff)
    lam_ex, ub_ex_tight, ub_ex_3p = _exact_closed_form_sphere_sup(P_t, V64, expm1_t, M_eff)

    tau_exact_vec = exact_thompson_distance(F_t, lD_t, F_h, lD_h, M_eff)
    tau_actual_max = float(np.max(tau_exact_vec))
    tau_actual_mean = float(np.mean(tau_exact_vec))

    cert_d1_global = float(np.max(dK_abs)) + float(np.max(val_log))
    cert_d3a_dec_vec = np.log1p(lam_dec)
    cert_d3a_ex_vec = np.log1p(lam_ex)
    cert_d3a_dec_max = float(np.max(cert_d3a_dec_vec))
    cert_d3a_ex_max = float(np.max(cert_d3a_ex_vec))
    cert_d3a_dec_ub_max = float(np.max(np.log1p(ub_dec_tight)))
    cert_d3a_ex_ub_max = float(np.max(np.log1p(ub_ex_tight)))

    out: dict[str, Any] = {
        "M_eff": M_eff,
        "tau_actual_max": tau_actual_max,
        "tau_actual_mean": tau_actual_mean,
        "cert_d1_global": cert_d1_global,
        "cert_d3a_decoded_max": cert_d3a_dec_max,
        "cert_d3a_decoded_mean": float(np.mean(cert_d3a_dec_vec)),
        "cert_d3a_exact_weight_max": cert_d3a_ex_max,
        "cert_d3a_exact_weight_mean": float(np.mean(cert_d3a_ex_vec)),
        "cert_d3a_decoded_ufree_max": cert_d3a_dec_ub_max,
        "cert_d3a_exact_ufree_max": cert_d3a_ex_ub_max,
        "cert_d3a_decoded_3p_max": float(np.max(np.log1p(ub_dec_3p))),
        "d3a_decoded_valid": bool(np.all(tau_exact_vec <= cert_d3a_dec_vec + 1e-9)),
        "d3a_exact_valid": bool(np.all(tau_exact_vec <= cert_d3a_ex_vec + 1e-9)),
        "tightening_ratio_d1_over_d3a_dec": float(cert_d1_global / max(cert_d3a_dec_max, 1e-12)),
    }

    # Optional Proposition D3b frozen-weight surrogate sandwich verification for subset U
    if protected_idx is not None and len(protected_idx) > 0:
        U_mask = np.zeros(K64.shape[0], dtype=bool)
        U_mask[protected_idx] = True
        not_U = ~U_mask
        # Base state S_hat^{(0)} = (Kh64, Vh64); protected state S_hat^{(U)} restores exact on U
        Kh_U = Kh64.copy()
        Vh_U = Vh64.copy()
        Kh_U[U_mask] = K64[U_mask]
        Vh_U[U_mask] = V64[U_mask]
        S_u = (Q64 @ Kh_U.T) * scaling
        m_u = np.max(S_u, axis=1, keepdims=True)
        W_u = np.exp(S_u - m_u)
        P_u = W_u / np.maximum(np.sum(W_u, axis=1, keepdims=True), 1e-300)

        # Evaluate Proposition D3b at u = 0 (denominator weights p_hat) to verify exact scalar sandwich
        E_frozen = np.sum(P_h[:, not_U] * expm1_t[:, not_U], axis=1)
        E_true = np.sum(P_u[:, not_U] * expm1_t[:, not_U], axis=1)
        Delta_plus = np.sum(P_h[:, U_mask] * expm1_t[:, U_mask], axis=1)
        Delta_minus = np.sum(P_h[:, U_mask] * (1.0 - np.exp(-t_mat[:, U_mask])), axis=1)
        lb = E_frozen / (1.0 + Delta_plus)
        ub = E_frozen / np.maximum(1.0 - Delta_minus, 1e-12)
        out["prop_d3b_frozen_sandwich"] = {
            "sandwich_valid": bool(np.all((E_true >= lb - 1e-10) & (E_true <= ub + 1e-10))),
            "max_ratio_true_over_frozen": float(np.max(E_true / np.maximum(E_frozen, 1e-12))),
            "min_ratio_true_over_frozen": float(np.min(E_true / np.maximum(E_frozen, 1e-12))),
            "mean_delta_plus": float(np.mean(Delta_plus)),
            "mean_delta_minus": float(np.mean(Delta_minus)),
        }
    return out


def compute_protection_scores_all_ten(
    Q_cal: np.ndarray,
    K_orig: np.ndarray,
    V_orig: np.ndarray,
    K_hat: np.ndarray,
    V_hat: np.ndarray,
    scaling: float,
    *,
    Q_test: Optional[np.ndarray] = None,
    M: Optional[float] = None,
    seed: int = 20261212,
) -> dict[str, np.ndarray]:
    """Compute per-token protection priority vectors for all 10 mandatory Pass 3 P1 strategies.

    Strategies 1..9 are STRICTLY CAUSAL (using only K_orig, V_orig, K_hat, V_hat, and Q_cal).
    Strategy 10 (`retrospective_oracle`) uses `Q_test` strictly as an offline upper bound!
    """
    L = K_orig.shape[0]
    Q64 = Q_cal.astype(np.float64, copy=False)
    K64 = K_orig.astype(np.float64, copy=False)
    V64 = V_orig.astype(np.float64, copy=False)
    Kh64 = K_hat.astype(np.float64, copy=False)
    Vh64 = V_hat.astype(np.float64, copy=False)
    M_eff = max(
        float(np.max(np.linalg.norm(V64, axis=1))),
        float(np.max(np.linalg.norm(Vh64, axis=1))),
        float(M) if M is not None else 0.0,
        1e-12,
    )

    # Causal attention on Q_cal (exact pre-compression S and quantized S_hat)
    S_t = (Q64 @ K64.T) * scaling
    S_t_sh = S_t - np.max(S_t, axis=1, keepdims=True)
    W_t = np.exp(S_t_sh)
    P_t = W_t / np.maximum(np.sum(W_t, axis=1, keepdims=True), 1e-300)
    F_t = P_t @ V64

    S_h = (Q64 @ Kh64.T) * scaling
    S_h_sh = S_h - np.max(S_h, axis=1, keepdims=True)
    W_h = np.exp(S_h_sh)
    P_h = W_h / np.maximum(np.sum(W_h, axis=1, keepdims=True), 1e-300)
    F_h = P_h @ Vh64

    # Residual norms
    k_res_norm = np.linalg.norm(K64 - Kh64, axis=1)
    v_res_norm = np.linalg.norm(V64 - Vh64, axis=1)
    comb_res_norm = (
        k_res_norm / (float(np.sqrt(np.mean(k_res_norm ** 2))) + 1e-12)
        + v_res_norm / (float(np.sqrt(np.mean(v_res_norm ** 2))) + 1e-12)
    )

    # Current attention-output-error sensitivity (first-order marginal reduction in ||F(q) - F_hat(q)||_2!)
    # Removing error on token j changes F_hat(q) -> F_hat(q) + p_j (v_j - v_hat_j) + (p_j - p_hat_j)(v_j - F_hat(q))
    # Project onto unit error direction e_dir(q) = (F(q) - F_hat(q)) / ||F(q) - F_hat(q)|| to get exact first-order drop!
    err_vec = F_t - F_h                                       # [Q, d_v]
    err_norm = np.maximum(np.linalg.norm(err_vec, axis=1, keepdims=True), 1e-12)
    e_dir = err_vec / err_norm                                # [Q, d_v]
    # Value residual contribution projected on error direction: p_hat_j * <e_dir(q), v_j - v_hat_j>
    dv_proj = e_dir @ (V64 - Vh64).T                          # [Q, L]
    # Weight shift contribution: (p_j - p_hat_j) * <e_dir(q), v_j - F_hat(q)>
    v_proj = e_dir @ V64.T                                    # [Q, L]
    fh_proj = np.sum(e_dir * F_h, axis=1, keepdims=True)      # [Q, 1]
    out_err_contrib = np.abs(P_h * dv_proj + (P_t - P_h) * (v_proj - fh_proj))  # [Q, L]
    cur_out_err_score = np.mean(out_err_contrib, axis=0)      # [L]

    # CAST contribution-weighted observable error (Theorem D3a + Prop D3b exact-weight modular objective!)
    # pi_j^{ub}(q) = p_j(q) * (1 + ||v_j||/(2M)) / (1 - ||F(q)||/(2M))
    dK_abs = np.abs(S_t - S_h)                                # [Q, L]
    val_log = np.log1p(v_res_norm / M_eff)                    # [L]
    expm1_t = np.expm1(np.minimum(dK_abs + val_log[None, :], 20.0))  # [Q, L]
    v_fac = 1.0 + np.linalg.norm(V64, axis=1) / max(2.0 * M_eff, 1e-12)
    f_fac = np.maximum(1.0 - np.linalg.norm(F_t, axis=1) / max(2.0 * M_eff, 1e-12), 0.5)
    pi_ub = (P_t / f_fac[:, None]) * v_fac[None, :]           # [Q, L]
    cast_cw_score = np.mean(pi_ub * expm1_t, axis=0)          # [L]

    rng = np.random.default_rng(seed)
    scores: dict[str, np.ndarray] = {
        "no_protection": np.zeros(L, dtype=np.float64),
        "random_protection": rng.random(L),
        "recent_token_protection": np.arange(L, dtype=np.float64),
        "attention_frequency_protection": np.mean(P_t, axis=0),
        "key_residual_norm_protection": k_res_norm,
        "value_residual_norm_protection": v_res_norm,
        "combined_residual_norm_protection": comb_res_norm,
        "current_output_error_protection": cur_out_err_score,
        "cast_contribution_weighted_protection": cast_cw_score,
    }

    # 10. Retrospective oracle protection (STRICTLY on held-out Q_test!)
    if Q_test is not None and Q_test.shape[0] > 0:
        Qt64 = Q_test.astype(np.float64, copy=False)
        St_te = (Qt64 @ K64.T) * scaling
        St_te_sh = St_te - np.max(St_te, axis=1, keepdims=True)
        Wt_te = np.exp(St_te_sh)
        Pt_te = Wt_te / np.maximum(np.sum(Wt_te, axis=1, keepdims=True), 1e-300)
        Ft_te = Pt_te @ V64
        Sh_te = (Qt64 @ Kh64.T) * scaling
        dK_te = np.abs(St_te - Sh_te)
        expm1_te = np.expm1(np.minimum(dK_te + val_log[None, :], 20.0))
        f_fac_te = np.maximum(1.0 - np.linalg.norm(Ft_te, axis=1) / max(2.0 * M_eff, 1e-12), 0.5)
        pi_ub_te = (Pt_te / f_fac_te[:, None]) * v_fac[None, :]
        scores["retrospective_oracle_protection"] = np.mean(pi_ub_te * expm1_te, axis=0)
    else:
        scores["retrospective_oracle_protection"] = cast_cw_score.copy()

    return scores


def benchmark_p1_protection_ablations(
    Q_cal: np.ndarray,
    Q_test: np.ndarray,
    K_hist: np.ndarray,
    V_hist: np.ndarray,
    scaling: float,
    *,
    bits_k: int = 4,
    bits_v: int = 4,
    group_size: int = 32,
    extra_budget_fracs: tuple[float, ...] = (0.0025, 0.005, 0.01, 0.02),
    F_suf_test: Optional[np.ndarray] = None,
    lse_suf_test: Optional[np.ndarray] = None,
    H: int = 256,
    seed: int = 20261212,
) -> dict[str, Any]:
    """Run all 10 mandatory Pass 3 P1 protection ablations at matched extra BF16 storage budgets.

    Uses IDENTICAL base quantizers and IDENTICAL extra overlay byte budgets (explicitly counting
    uint32 indices, BF16 replacement K+V atoms, and 16-byte header alignment overhead).
    """
    L, d_k = K_hist.shape
    d_v = V_hist.shape[1]
    bf16_tok_bytes = (d_k + d_v) * 2
    full_bf16_bytes = int(L * bf16_tok_bytes)
    M_val = float(np.max(np.linalg.norm(V_hist.astype(np.float64), axis=1))) + 1e-12

    # Base uniform quantized representation (ALL 10 strategies share this exact packed state!)
    pkk = pack_quantized_matrix(K_hist, bits=bits_k, axis=0, group_size=group_size)
    pkv = pack_quantized_matrix(V_hist, bits=bits_v, axis=1, group_size=group_size)
    K_hat_base = unpack_quantized_matrix(pkk)
    V_hat_base = project_admissible_values(unpack_quantized_matrix(pkv), M_val)
    kb, kpb, kpad, ktmp = pkk.byte_counts()
    vb, vpb, vpad, vtmp = pkv.byte_counts()
    base_bytes = int(kb + vb + kpb + vpb + kpad + vpad + 32)

    # Exact per-token overlay cost: BF16 K_j (2*d_k) + BF16 V_j (2*d_v) + uint32 index (4 bytes)
    overlay_tok_bytes = bf16_tok_bytes + 4
    overlay_align_header = 16  # 16-byte tensor alignment overhead

    scores_all = compute_protection_scores_all_ten(
        Q_cal, K_hist, V_hist, K_hat_base, V_hat_base, scaling, Q_test=Q_test, M=M_val, seed=seed
    )

    # Base (no protection) evaluation
    base_m = eval_quantized_head_metrics(
        Q_test, K_hist, V_hist, K_hat_base, V_hat_base, scaling,
        F_suf_test=F_suf_test, lse_suf_test=lse_suf_test, M=M_val, H=H,
    )
    base_c = compute_contribution_weighted_certificate(
        Q_test, K_hist, V_hist, K_hat_base, V_hat_base, scaling, M=M_val
    )

    by_budget: dict[str, Any] = {}
    for frac in extra_budget_fracs:
        b_tag = f"{frac * 100:.2f}pct"
        extra_budget_bytes = int(round(full_bf16_bytes * frac))
        n_prot = max(1, min(L, (extra_budget_bytes - overlay_align_header) // overlay_tok_bytes))
        actual_extra_bytes = int(n_prot * overlay_tok_bytes + overlay_align_header)
        actual_extra_frac = actual_extra_bytes / max(full_bf16_bytes, 1)
        total_bytes = base_bytes + actual_extra_bytes

        strat_results: dict[str, Any] = {}
        for sname, sc_vec in scores_all.items():
            if sname == "no_protection":
                strat_results[sname] = {
                    "n_prot": 0,
                    "extra_bytes": 0,
                    "extra_byte_frac": 0.0,
                    "total_byte_ratio": round(base_bytes / full_bf16_bytes, 5),
                    "out_err_mean": base_m["out_err_mean"],
                    "lse_err_mean": base_m["lse_err_mean"],
                    "dH_mean": base_m["dH_mean"],
                    "suffix_err_mean": base_m.get("suffix_err_mean", base_m["out_err_mean"]),
                    "tau_actual_max": base_c["tau_actual_max"],
                    "cert_d3a_decoded_max": base_c["cert_d3a_decoded_max"],
                }
                continue
            prot_idx = np.argpartition(sc_vec, -n_prot)[-n_prot:]
            Kh_p = K_hat_base.copy()
            Vh_p = V_hat_base.copy()
            Kh_p[prot_idx] = K_hist[prot_idx]
            Vh_p[prot_idx] = V_hist[prot_idx]
            m_p = eval_quantized_head_metrics(
                Q_test, K_hist, V_hist, Kh_p, Vh_p, scaling,
                F_suf_test=F_suf_test, lse_suf_test=lse_suf_test, M=M_val, H=H,
            )
            c_p = compute_contribution_weighted_certificate(
                Q_test, K_hist, V_hist, Kh_p, Vh_p, scaling, M=M_val
            )
            strat_results[sname] = {
                "n_prot": int(n_prot),
                "extra_bytes": actual_extra_bytes,
                "extra_byte_frac": round(actual_extra_frac, 5),
                "total_byte_ratio": round(total_bytes / full_bf16_bytes, 5),
                "out_err_mean": m_p["out_err_mean"],
                "lse_err_mean": m_p["lse_err_mean"],
                "dH_mean": m_p["dH_mean"],
                "suffix_err_mean": m_p.get("suffix_err_mean", m_p["out_err_mean"]),
                "tau_actual_max": c_p["tau_actual_max"],
                "cert_d3a_decoded_max": c_p["cert_d3a_decoded_max"],
            }
        by_budget[b_tag] = {
            "target_extra_frac": frac,
            "n_prot": int(n_prot),
            "actual_extra_bytes": actual_extra_bytes,
            "actual_extra_frac": round(actual_extra_frac, 5),
            "base_byte_ratio": round(base_bytes / full_bf16_bytes, 5),
            "total_byte_ratio": round(total_bytes / full_bf16_bytes, 5),
            "strategies": strat_results,
        }

    return {
        "config": {
            "L": L, "d_k": d_k, "d_v": d_v,
            "bits_k": bits_k, "bits_v": bits_v, "group_size": group_size,
            "full_bf16_bytes": full_bf16_bytes,
            "base_packed_bytes": base_bytes,
            "overlay_bytes_per_protected_tok": overlay_tok_bytes,
            "overlay_align_header_bytes": overlay_align_header,
        },
        "by_extra_budget": by_budget,
    }
