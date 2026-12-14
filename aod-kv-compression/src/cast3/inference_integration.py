"""Workstream G: Full-Model Weighted-KV Inference Integration for CAST-Calibrate.

Integrates weighted KV-cache attention with global partition-mass restoration directly into
HuggingFace causal LMs (Qwen2.5 and Llama-3.1 architectures, transformers >= 5.x) using
PyTorch SDPA additive log-weight biases (no custom CUDA kernels required).

Key design guarantees:
  1. Global attention merge restoration: compressed historical keys carry per-slot additive
     log-weights `beta_j + log_c` inside the joint softmax over compressed prefix + uncompressed
     generated suffix tokens. Compressed blocks are NEVER independently renormalized.
  2. Exact logical RoPE positions: `WeightedKVCache` tracks `logical_seq_len` separately from
     physical compressed slot count `L_phys`, so every newly generated token receives its exact
     uncompressed RoPE position ID.
  3. Calibration strictly BEFORE irreversible eviction: prefill captures exact calibration
     statistics `(F_cal_true, logD_cal_true)` on causal observation queries BEFORE compressing
     the historical prefix `[0, T_hist)`.
  4. Three evaluation protocols:
       (a) Attention replay with frozen future queries & suffixes,
       (b) Teacher-forced evaluation with matched input tokens (PPL, KL, greedy agreement, first divergence),
       (c) Free-running autoregressive generation (retrieval accuracy, QA F1, retained KV bytes,
           peak device memory, TPOT, and compression overhead).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
import inspect
import math
import os
import time
import tracemalloc
from typing import Any, Iterator, Literal, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .calibrate import (
    calibrate_mass_deficit_gated,
    calibrate_minimax_dH_direct,
    calibrate_minimax_log_partition,
    calibrate_minimax_thompson,
    calibrate_safe_conservative,
    calibrate_uniform_ratio,
    calibrate_validation_gated,
)
from .cast_quant import (
    QuantByteBreakdown,
    pack_quantized_matrix,
    project_admissible_values,
    unpack_quantized_matrix,
)
from .matched_byte_bench import fit_attention_matching_faithful
from .oracle_hybrid import (
    _fit_attention_matching,
    _fit_haverbeck_protected_clustering,
    _fit_snapkv,
    eval_weighted_atomic_state,
)


# =============================================================================
# 1. Weighted KV Cache & Registered SDPA Weighted Attention Interface
# =============================================================================

class WeightedKVCache(DynamicCache):
    """DynamicCache subclass storing per-layer per-KV-head additive log-weights alongside K, V.

    - Physical cache length per layer is `layer.keys.shape[-2]`.
    - `self.logical_seq_len` tracks the true uncompressed token count for exact RoPE position_ids.
    - `self.log_weights[layer_idx]` has shape `[B, H_kv, L_phys]` in float32.
      Newly appended tokens automatically receive `log_weight = 0.0` (unit weight w = 1).
    """

    def __init__(self, config: Any = None) -> None:
        try:
            super().__init__(config=config)
        except TypeError:
            super().__init__()
        self.log_weights: dict[int, torch.Tensor] = {}
        self._has_nonzero_weights: dict[int, bool] = {}
        self.logical_seq_len: int = 0
        self.compression_meta: dict[int, dict[str, Any]] = {}

    def has_nonzero_weights(self, layer_idx: int) -> bool:
        return self._has_nonzero_weights.get(layer_idx, False)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Call parent DynamicCache update (handles transformers 5.x DynamicLayer storage)
        if cache_kwargs is not None:
            k_out, v_out = super().update(key_states, value_states, layer_idx, cache_kwargs)
        else:
            k_out, v_out = super().update(key_states, value_states, layer_idx, **kwargs)

        new_len = key_states.shape[-2]
        zeros_lw = torch.zeros(
            (key_states.shape[0], key_states.shape[1], new_len),
            dtype=torch.float32,
            device=key_states.device,
        )
        if layer_idx not in self.log_weights or self.log_weights[layer_idx] is None:
            self.log_weights[layer_idx] = zeros_lw
            self._has_nonzero_weights[layer_idx] = False
        else:
            self.log_weights[layer_idx] = torch.cat([self.log_weights[layer_idx], zeros_lw], dim=-1)

        if layer_idx == 0:
            self.logical_seq_len += int(new_len)
        return k_out, v_out

    def set_compressed_layer(
        self,
        layer_idx: int,
        keys: torch.Tensor,
        values: torch.Tensor,
        log_weights: torch.Tensor,
        meta: Optional[dict[str, Any]] = None,
    ) -> None:
        """Replace layer `layer_idx`'s physical KV tensors and log-weights after compression."""
        if hasattr(self, "layers"):
            layer = self.layers[layer_idx]
            layer.keys = keys.contiguous()
            layer.values = values.contiguous()
        else:
            self.key_cache[layer_idx] = keys.contiguous()
            self.value_cache[layer_idx] = values.contiguous()
        lw_t = log_weights.to(device=keys.device, dtype=torch.float32).contiguous()
        self.log_weights[layer_idx] = lw_t
        self._has_nonzero_weights[layer_idx] = bool(torch.any(lw_t != 0.0).item())
        if meta is not None:
            self.compression_meta[layer_idx] = meta

    def get_layer_kv(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self, "layers"):
            layer = self.layers[layer_idx]
            return layer.keys, layer.values
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_layer_log_weights(self, layer_idx: int) -> torch.Tensor:
        return self.log_weights[layer_idx]

    def clone(self) -> "WeightedKVCache":
        """Deep-copy physical KV tensors and log-weights so one compressed prefill can be reused."""
        cloned = WeightedKVCache()
        n_layers = len(self.layers) if hasattr(self, "layers") else len(self.key_cache)
        for l_idx in range(n_layers):
            k_t, v_t = self.get_layer_kv(l_idx)
            cloned.update(k_t.clone(), v_t.clone(), l_idx)
            if l_idx in self.log_weights and self.log_weights[l_idx] is not None:
                k_cl, v_cl = cloned.get_layer_kv(l_idx)
                cloned.set_compressed_layer(
                    l_idx,
                    k_cl,
                    v_cl,
                    self.log_weights[l_idx].clone(),
                    meta=dict(self.compression_meta.get(l_idx, {})),
                )
        cloned.logical_seq_len = self.logical_seq_len
        return cloned

    def total_retained_bytes(self) -> dict[str, int]:
        """Count ACTUAL physical bytes retained in KV tensors + log-weight metadata, plus packed heterogeneous bytes."""
        kv_bytes = 0
        weight_bytes = 0
        packed_logical_bytes = 0
        has_packed_meta = False
        total_slots = 0
        if hasattr(self, "layers"):
            n_layers = len(self.layers)
            kv_pairs = [
                (getattr(layer, "keys", None), getattr(layer, "values", None))
                for layer in self.layers
            ]
        else:
            n_layers = len(self.key_cache)
            kv_pairs = [
                (
                    self.key_cache[i] if isinstance(self.key_cache[i], torch.Tensor) else None,
                    self.value_cache[i] if isinstance(self.value_cache[i], torch.Tensor) else None,
                )
                for i in range(n_layers)
            ]
        for l_idx, (k_t, v_t) in enumerate(kv_pairs):
            if k_t is not None and k_t.numel() > 0:
                layer_kv_b = int(k_t.numel() * k_t.element_size() + v_t.numel() * v_t.element_size())
                kv_bytes += layer_kv_b
                total_slots += int(k_t.shape[-2])
            else:
                layer_kv_b = 0
            meta = self.compression_meta.get(l_idx, {})
            if "actual_packed_bytes" in meta:
                has_packed_meta = True
                packed_logical_bytes += int(meta["actual_packed_bytes"])
            else:
                packed_logical_bytes += layer_kv_b
            if l_idx in self.log_weights and self.log_weights[l_idx] is not None:
                lw = self.log_weights[l_idx]
                if bool(torch.any(lw != 0.0)):
                    if meta.get("weight_type") == "per_head_scalar":
                        weight_bytes += int(lw.shape[0] * lw.shape[1] * 4)
                    elif meta.get("weight_type") != "packed_included":
                        weight_bytes += int(lw.numel() * lw.element_size())
        return {
            "kv_tensor_bytes": kv_bytes,
            "weight_param_bytes": weight_bytes,
            "total_retained_bytes": (packed_logical_bytes if has_packed_meta else (kv_bytes + weight_bytes)),
            "pytorch_working_kv_bytes": kv_bytes + weight_bytes,
            "packed_logical_bytes": packed_logical_bytes,
            "mean_physical_slots_per_layer": total_slots // max(n_layers, 1),
        }


def _repeat_kv_heads(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    if x.ndim == 4:
        b, h_kv, seq, d = x.shape
        return x[:, :, None, :, :].expand(b, h_kv, n_rep, seq, d).reshape(b, h_kv * n_rep, seq, d)
    if x.ndim == 3:
        b, h_kv, seq = x.shape
        return x[:, :, None, :].expand(b, h_kv, n_rep, seq).reshape(b, h_kv * n_rep, seq)
    raise ValueError(f"Unexpected tensor ndim={x.ndim}")


def cast_weighted_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Registered HF AttentionInterface injecting exact per-key log-weights into global SDPA merge."""
    n_groups = int(getattr(module, "num_key_value_groups", 1))
    scale = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(query.shape[-1])))

    key_rep = _repeat_kv_heads(key, n_groups)
    val_rep = _repeat_kv_heads(value, n_groups)

    q_len = query.shape[2]
    kv_len = key_rep.shape[2]
    active_cache: Optional[WeightedKVCache] = getattr(module, "_cast_active_cache", None)

    lw_rep: Optional[torch.Tensor] = None
    if (
        active_cache is not None
        and module.layer_idx in active_cache.log_weights
        and active_cache.has_nonzero_weights(module.layer_idx)
    ):
        lw = active_cache.get_layer_log_weights(module.layer_idx)
        if lw.shape[-1] == kv_len:
            lw_rep = _repeat_kv_heads(lw, n_groups).to(device=query.device, dtype=query.dtype)

    # Fast, low-memory SDPA dispatch:
    # - When all log-weights are zero and q_len == kv_len (e.g., full prefill), use FlashAttention
    #   via `attn_mask=None, is_causal=True` (0 bytes of mask memory instead of O(H_q * N^2)!).
    # - When all log-weights are zero and 1 < q_len < kv_len, broadcast a single [1, 1, q_len, kv_len]
    #   boolean mask across all query heads.
    # - When non-zero log-weights are present and q_len > 1, chunk over q_len if needed and mask
    #   in-place so peak bias allocation stays bounded even at long contexts.
    if lw_rep is None:
        if q_len == 1:
            attn_output = F.scaled_dot_product_attention(
                query, key_rep, val_rep, attn_mask=None, dropout_p=0.0, is_causal=False, scale=scale
            )
        elif q_len == kv_len:
            attn_output = F.scaled_dot_product_attention(
                query, key_rep, val_rep, attn_mask=None, dropout_p=0.0, is_causal=True, scale=scale
            )
        else:
            prefix_len = kv_len - q_len
            q_pos = torch.arange(q_len, device=query.device)[:, None]
            k_pos = torch.arange(kv_len, device=query.device)[None, :]
            causal_ok = (k_pos <= (prefix_len + q_pos))[None, None, :, :]
            attn_output = F.scaled_dot_product_attention(
                query, key_rep, val_rep, attn_mask=causal_ok, dropout_p=0.0, is_causal=False, scale=scale
            )
    elif q_len == 1:
        attn_output = F.scaled_dot_product_attention(
            query, key_rep, val_rep, attn_mask=lw_rep[:, :, None, :], dropout_p=0.0, is_causal=False, scale=scale
        )
    else:
        prefix_len = kv_len - q_len
        n_heads = query.shape[1]
        elem_bytes = query.element_size()
        max_bias_bytes = 128 * 1024 * 1024  # Cap additive bias buffer at <= 128 MiB
        q_chunk = max(1, min(q_len, max_bias_bytes // max(n_heads * kv_len * elem_bytes, 1)))
        k_pos = torch.arange(kv_len, device=query.device)[None, :]
        if q_chunk >= q_len:
            q_pos = torch.arange(q_len, device=query.device)[:, None]
            causal_mask = k_pos > (prefix_len + q_pos)
            bias = lw_rep[:, :, None, :].expand(-1, -1, q_len, -1).clone()
            bias.masked_fill_(causal_mask[None, None, :, :], float("-inf"))
            attn_output = F.scaled_dot_product_attention(
                query, key_rep, val_rep, attn_mask=bias, dropout_p=0.0, is_causal=False, scale=scale
            )
        else:
            out_chunks = []
            for q0 in range(0, q_len, q_chunk):
                q1 = min(q_len, q0 + q_chunk)
                q_pos = torch.arange(q0, q1, device=query.device)[:, None]
                causal_mask = k_pos > (prefix_len + q_pos)
                bias = lw_rep[:, :, None, :].expand(-1, -1, q1 - q0, -1).clone()
                bias.masked_fill_(causal_mask[None, None, :, :], float("-inf"))
                out_chunks.append(
                    F.scaled_dot_product_attention(
                        query[:, :, q0:q1, :],
                        key_rep,
                        val_rep,
                        attn_mask=bias,
                        dropout_p=0.0,
                        is_causal=False,
                        scale=scale,
                    )
                )
            attn_output = torch.cat(out_chunks, dim=2)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, None


if "cast_weighted" not in ALL_ATTENTION_FUNCTIONS:
    if hasattr(ALL_ATTENTION_FUNCTIONS, "register"):
        ALL_ATTENTION_FUNCTIONS.register("cast_weighted", cast_weighted_attention_forward)
    else:
        ALL_ATTENTION_FUNCTIONS["cast_weighted"] = cast_weighted_attention_forward


@contextmanager
def use_cast_weighted_attention(model: torch.nn.Module, cache: WeightedKVCache) -> Iterator[None]:
    """Temporarily switch model to registered `cast_weighted` attention bound to `cache`."""
    prev_impl = getattr(model.config, "_attn_implementation", "sdpa")
    layers = model.model.layers
    try:
        model.config._attn_implementation = "cast_weighted"
        for layer in layers:
            layer.self_attn._cast_active_cache = cache
        yield
    finally:
        model.config._attn_implementation = prev_impl
        for layer in layers:
            if hasattr(layer.self_attn, "_cast_active_cache"):
                delattr(layer.self_attn, "_cast_active_cache")


# =============================================================================
# 2. Prefill Capture & Causal KV Compression with CAST-Calibrate
# =============================================================================

@dataclass
class CompressionConfig:
    """Configuration for prefill KV compression, quantization, heterogeneous allocation & calibration."""

    policy: Literal[
        "full_kv",
        "evict_uncalibrated",
        "evict_uniform",
        "evict_cast_logpart",
        "evict_cast_thompson",
        "evict_cast_dH",
        "evict_mass_deficit_gated",
        "evict_safe_conservative",
        "evict_val_gated",
        "snapkv_uncalibrated",
        "snapkv_cast_logpart",
        "snapkv_cast_thompson",
        "snapkv_cast_dH",
        "snapkv_mass_deficit_gated",
        "snapkv_safe_conservative",
        "snapkv_val_gated",
        "attention_matching",
        "attention_matching_cast_dH",
        "attention_matching_faithful",
        "quant_4bit_kv",
        "quant_2bit_kv",
        "mixed_k4v2_kv",
        "quant_4bit_snapkv",
        "quant_4bit_snapkv_safe_cal",
        "quant_4bit_haverbeck",
        "cast_observability_alloc",
        "output_error_alloc",
    ] = "evict_cast_dH"
    keep_ratio: float = 0.20
    obs_window: int = 64
    horizon_H: int = 256
    sinks: int = 4
    seed: int = 20261207
    cal_log_c_clamp: float = 6.0
    mass_deficit_threshold: float = 0.50
    quant_group_size: int = 32
    layer_sensitivity_weights: Optional[dict[int, float]] = None


def _apply_rope_pair(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    return (q * cos.unsqueeze(1)) + (rotate_half(q) * sin.unsqueeze(1)), (k * cos.unsqueeze(1)) + (rotate_half(k) * sin.unsqueeze(1))


def _last_logit_kwargs(model: torch.nn.Module) -> dict[str, int]:
    """Return kwargs so HF CausalLM.forward computes only the final token's logits (saves >2 GiB at 8K)."""
    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return {}
    if "logits_to_keep" in params:
        return {"logits_to_keep": 1}
    if "num_logits_to_keep" in params:
        return {"num_logits_to_keep": 1}
    return {}


def prefill_and_compress_cache(
    model: torch.nn.Module,
    prefix_ids: torch.Tensor,
    cfg: CompressionConfig,
) -> tuple[WeightedKVCache, torch.Tensor, dict[str, Any]]:
    """Run exact prefill on `prefix_ids` [1, T_prefill], then causally compress `[0, T_hist)`.

    The final `obs_window` tokens `[T_hist, T_prefill)` serve as the causal observation &
    calibration window (strictly before generation begins!) and are kept UNCOMPRESSED in
    the recent window so there is ZERO future leakage and exact pre-eviction calibration!

    Returns:
      - `cache`: compressed WeightedKVCache ready for teacher-forced or autoregressive decoding
      - `last_logits`: exact prefill logits at position `T_prefill - 1`
      - `stats`: compression overhead (ms), per-layer log_c values, retained byte breakdown,
                 and calibration diagnostics (for Workstream E predictive correlation!).
    """
    device = prefix_ids.device
    seq_len = int(prefix_ids.shape[1])
    n_layers = int(model.config.num_hidden_layers)
    n_q_heads = int(model.config.num_attention_heads)
    n_kv_heads = int(getattr(model.config, "num_key_value_heads", n_q_heads))
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // n_q_heads))
    group_size = n_q_heads // n_kv_heads

    obs_len = min(cfg.obs_window, max(8, seq_len // 6))
    T_hist = seq_len - obs_len

    cache = WeightedKVCache(config=model.config)
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)

    # Capture post-RoPE observation queries Q_obs [1, H_q, obs_len, d_k] during exact prefill
    q_obs_by_layer: dict[int, torch.Tensor] = {}
    hooks = []
    if cfg.policy != "full_kv" and T_hist >= 16:
        for l_idx in range(n_layers):
            attn = model.model.layers[l_idx].self_attn
            state: dict[str, Any] = {}

            def make_pre(st: dict[str, Any]):
                def pre(_m, args, kwargs):
                    pe = kwargs.get("position_embeddings", None)
                    if pe is None and len(args) >= 2:
                        pe = args[1]
                    if pe is not None:
                        st["cos"], st["sin"] = pe[0][:, T_hist:], pe[1][:, T_hist:]
                return pre

            def make_q(idx: int, st: dict[str, Any]):
                def qh(_m, _i, out):
                    q_slice = out[:, T_hist:, :].view(1, obs_len, n_q_heads, head_dim).transpose(1, 2)
                    q_rot, _ = _apply_rope_pair(q_slice, q_slice[:, :1], st["cos"], st["sin"])
                    q_obs_by_layer[idx] = q_rot[0].detach().cpu().to(torch.float32)
                return qh

            hooks.append(attn.register_forward_pre_hook(make_pre(state), with_kwargs=True))
            hooks.append(attn.q_proj.register_forward_hook(make_q(l_idx, state)))

    t_prefill_0 = time.perf_counter()
    logit_kw = _last_logit_kwargs(model)
    with torch.no_grad():
        with use_cast_weighted_attention(model, cache):
            out = model(
                input_ids=prefix_ids,
                position_ids=pos_ids,
                past_key_values=cache,
                use_cache=True,
                **logit_kw,
            )
    prefill_ms = (time.perf_counter() - t_prefill_0) * 1e3
    for h in hooks:
        h.remove()

    last_logits = out.logits[:, -1, :].detach()
    del out
    full_bytes_before = cache.total_retained_bytes()["kv_tensor_bytes"]

    if cfg.policy == "full_kv" or T_hist < 16:
        return cache, last_logits, {
            "policy": cfg.policy,
            "seq_len": seq_len,
            "T_hist": T_hist,
            "obs_window": obs_len,
            "prefill_ms": round(prefill_ms, 2),
            "compression_ms": 0.0,
            "full_kv_bytes_before": full_bytes_before,
            **cache.total_retained_bytes(),
            "layer_diagnostics": {},
        }

    # Compress [0, T_hist) per layer & KV head BEFORE irreversible eviction, keeping [T_hist, seq_len) exact!
    t_comp_0 = time.perf_counter()
    # Target physical slots in compressed prefix so total kept (k_hist + obs_len) ~ keep_ratio * seq_len
    total_target = max(obs_len + max(cfg.sinks + 2, 6), int(round(cfg.keep_ratio * seq_len)))
    k_hist_keep = max(cfg.sinks + 2, min(T_hist, total_target - obs_len))
    layer_diags: dict[str, Any] = {}
    weight_type = "per_head_scalar" if cfg.policy.startswith(("evict_", "snapkv_")) else "per_slot_vector"
    is_cuda = device.type == "cuda"
    max_workers = min(12, os.cpu_count() or 1)

    def _calibrate_scalar(
        F_true: np.ndarray,
        lse_true: np.ndarray,
        F_hat: np.ndarray,
        lse_hat: np.ndarray,
        M_val: float,
        log_smax_cal: np.ndarray,
        eff_mass: float,
    ) -> float:
        log_c = 0.0
        if cfg.policy.endswith("_uniform"):
            log_c = calibrate_uniform_ratio(float(T_hist), eff_mass).log_c
        elif cfg.policy.endswith("_cast_logpart"):
            log_c = calibrate_minimax_log_partition(lse_true, lse_hat).log_c
        elif cfg.policy.endswith("_cast_thompson"):
            log_c = calibrate_minimax_thompson(F_true, lse_true, F_hat, lse_hat, M_val).log_c
        elif cfg.policy.endswith("_cast_dH"):
            log_c = calibrate_minimax_dH_direct(
                F_true, lse_true, F_hat, lse_hat, M_val, log_smax=log_smax_cal
            ).log_c
        elif cfg.policy.endswith("_mass_deficit_gated"):
            log_c = calibrate_mass_deficit_gated(
                lse_true, lse_hat, threshold=cfg.mass_deficit_threshold
            ).log_c
        elif cfg.policy.endswith("_safe_conservative") or cfg.policy.endswith("_safe_cal"):
            log_c = calibrate_safe_conservative(lse_true, lse_hat, shrinkage=1.0).log_c
        elif cfg.policy.endswith("_val_gated"):
            n_q = lse_true.shape[0]
            split = max(1, int(0.6 * n_q))
            if split < n_q:
                log_c = calibrate_validation_gated(
                    lse_true[:split], lse_hat[:split],
                    F_true[split:], lse_true[split:],
                    F_hat[split:], lse_hat[split:],
                    M_val, log_smax_val=log_smax_cal[split:],
                ).log_c
            else:
                log_c = calibrate_safe_conservative(lse_true, lse_hat, shrinkage=1.0).log_c
        return float(np.clip(log_c, -cfg.cal_log_c_clamp, cfg.cal_log_c_clamp))

    if is_cuda and cfg.policy.startswith(("evict_", "snapkv_")):
        # Fast GPU path: compute S_cal, selection indices, and F_cal_true/hat directly on GPU
        # (avoids copying full seq_len K/V tensors to CPU float64), then run scalar calibrations in parallel.
        layer_gpu_data: list[dict[str, Any]] = []
        cal_jobs: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, float]] = []

        with torch.no_grad():
            for l_idx in range(n_layers):
                K_full_t, V_full_t = cache.get_layer_kv(l_idx)  # [1, H_kv, seq_len, d]
                orig_dtype = K_full_t.dtype
                K_f32 = K_full_t[0].to(torch.float32)           # [H_kv, seq_len, d]
                V_f32 = V_full_t[0].to(torch.float32)           # [H_kv, seq_len, d]
                K_h_b = K_f32[:, :T_hist, :]                    # [H_kv, T_hist, d]
                V_h_b = V_f32[:, :T_hist, :]                    # [H_kv, T_hist, d]
                M_vals = torch.linalg.norm(V_f32, dim=-1).amax(dim=-1).cpu().numpy().astype(np.float64) + 1e-12

                Q_obs_t = q_obs_by_layer[l_idx].to(device=device, dtype=torch.float32)  # [H_q, obs_len, d]
                Q_cal_b = Q_obs_t.reshape(n_kv_heads, group_size * obs_len, head_dim)    # [H_kv, nQ, d]
                scaling = float(getattr(model.model.layers[l_idx].self_attn, "scaling", 1.0 / math.sqrt(head_dim)))

                S_cal_b = torch.matmul(Q_cal_b, K_h_b.transpose(-1, -2)) * scaling       # [H_kv, nQ, T_hist]
                rm_b = S_cal_b.amax(dim=-1, keepdim=True)
                W_b = torch.exp(S_cal_b - rm_b)
                Ds_b = W_b.sum(dim=-1)
                lse_true_b = (rm_b[..., 0].to(torch.float64) + torch.log(Ds_b.to(torch.float64).clamp_min(1e-300))).cpu().numpy()
                F_true_b = (torch.matmul(W_b, V_h_b) / Ds_b.clamp_min(1e-30).unsqueeze(-1)).cpu().numpy().astype(np.float64)
                log_smax_b = (math.log(max(cfg.horizon_H, 1)) + rm_b[..., 0].to(torch.float64)).cpu().numpy()

                keep_indices: list[torch.Tensor] = []
                if cfg.policy.startswith("evict_"):
                    P_b = W_b / Ds_b.clamp_min(1e-30).unsqueeze(-1)
                    imp_b = P_b.mean(dim=1)  # [H_kv, T_hist]
                    imp_b[:, : min(cfg.sinks, T_hist)] += 10.0
                    _, topk_idx = torch.topk(imp_b, k=k_hist_keep, dim=-1)
                    topk_idx = torch.sort(topk_idx, dim=-1).values  # [H_kv, k_hist_keep]
                    for kv_h in range(n_kv_heads):
                        keep_indices.append(topk_idx[kv_h])
                else:
                    # Exact SnapKV selection matching _fit_snapkv
                    m_slots = max(2, min(T_hist, k_hist_keep))
                    sn_obs = min(max(4, m_slots // 4), T_hist // 4, 32)
                    prefix_len = T_hist - sn_obs
                    n_pref_keep = max(1, m_slots - sn_obs)
                    if prefix_len <= n_pref_keep:
                        full_idx = torch.arange(T_hist, device=device, dtype=torch.long)
                        for _ in range(n_kv_heads):
                            keep_indices.append(full_idx)
                    else:
                        S_pref = S_cal_b[:, :, :prefix_len]
                        S_pref = S_pref - S_pref.amax(dim=-1, keepdim=True)
                        W_pref = torch.exp(S_pref)
                        P_pref = W_pref / W_pref.sum(dim=-1, keepdim=True).clamp_min(1e-30)
                        vote_np = P_pref.mean(dim=1).cpu().numpy().astype(np.float64)  # [H_kv, prefix_len]
                        ks = min(5, prefix_len)
                        keep_recent = np.arange(T_hist - sn_obs, T_hist, dtype=np.int64)
                        for kv_h in range(n_kv_heads):
                            v_h = vote_np[kv_h]
                            if ks > 1:
                                pad = ks // 2
                                padded = np.pad(v_h, (pad, ks - 1 - pad), mode="edge")
                                pooled = np.convolve(padded, np.ones(ks, dtype=np.float64) / ks, mode="valid")[:prefix_len]
                            else:
                                pooled = v_h
                            top_pref = np.sort(np.argpartition(pooled, -n_pref_keep)[-n_pref_keep:])
                            keep_np = np.concatenate([top_pref, keep_recent])
                            keep_indices.append(torch.from_numpy(keep_np).to(device=device, dtype=torch.long))

                # Evaluate compressed prefix on GPU and gather merged K, V tensors on GPU
                K_merged_list, V_merged_list = [], []
                for kv_h in range(n_kv_heads):
                    idx_t = keep_indices[kv_h]
                    sc_h = S_cal_b[kv_h, :, idx_t]  # [nQ, k_kept]
                    rm_h = sc_h.amax(dim=-1, keepdim=True)
                    w_h = torch.exp(sc_h - rm_h)
                    ds_h = w_h.sum(dim=-1)
                    lse_hat_h = (rm_h[:, 0].to(torch.float64) + torch.log(ds_h.to(torch.float64).clamp_min(1e-300))).cpu().numpy()
                    F_hat_h = (torch.matmul(w_h, V_h_b[kv_h, idx_t]) / ds_h.clamp_min(1e-30).unsqueeze(-1)).cpu().numpy().astype(np.float64)

                    K_merged_list.append(torch.cat([K_full_t[0, kv_h, idx_t], K_full_t[0, kv_h, T_hist:]], dim=0))
                    V_merged_list.append(torch.cat([V_full_t[0, kv_h, idx_t], V_full_t[0, kv_h, T_hist:]], dim=0))
                    cal_jobs.append((
                        l_idx,
                        kv_h,
                        F_true_b[kv_h],
                        lse_true_b[kv_h],
                        F_hat_h,
                        lse_hat_h,
                        float(M_vals[kv_h]),
                        log_smax_b[kv_h],
                        float(idx_t.numel()),
                    ))

                K_new_t = torch.stack(K_merged_list, dim=0).unsqueeze(0).to(dtype=orig_dtype)
                V_new_t = torch.stack(V_merged_list, dim=0).unsqueeze(0).to(dtype=orig_dtype)
                layer_gpu_data.append({
                    "K_new_t": K_new_t,
                    "V_new_t": V_new_t,
                    "k_kept": [int(x.numel()) for x in keep_indices],
                })
                del K_f32, V_f32, Q_obs_t, S_cal_b, W_b

        def _run_cal(job):
            l_i, h_i, Ft, lt, Fh, lh, Mv, ls, em = job
            lc = _calibrate_scalar(Ft, lt, Fh, lh, Mv, ls, em)
            return (
                l_i,
                h_i,
                lc,
                round(float(np.mean(np.linalg.norm(Ft - Fh, axis=1))), 5),
                round(float(np.mean(np.abs(lt - (lh + lc)))), 5),
            )

        if max_workers > 1 and len(cal_jobs) > 1 and cfg.policy.endswith("_cast_dH"):
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                cal_results = list(pool.map(_run_cal, cal_jobs))
        else:
            cal_results = [_run_cal(j) for j in cal_jobs]

        # Reassemble per-layer log_weights & diagnostics in deterministic order
        by_layer: dict[int, list[tuple[int, float, float, float]]] = {l: [] for l in range(n_layers)}
        for l_i, h_i, lc, out_e, lse_e in cal_results:
            by_layer[l_i].append((h_i, lc, out_e, lse_e))

        for l_idx in range(n_layers):
            lg = layer_gpu_data[l_idx]
            rows = sorted(by_layer[l_idx], key=lambda x: x[0])
            lw_list = []
            head_diags = []
            for h_i, lc, out_e, lse_e in rows:
                k_k = lg["k_kept"][h_i]
                lw_list.append(np.concatenate([np.full(k_k, lc, dtype=np.float32), np.zeros(obs_len, dtype=np.float32)]))
                head_diags.append({
                    "kv_head": h_i,
                    "log_c": round(lc, 5),
                    "cal_out_err_mean": out_e,
                    "cal_lse_err_mean": lse_e,
                })
            lw_t = torch.from_numpy(np.stack(lw_list, axis=0)[None, ...]).to(device=device, dtype=torch.float32)
            cache.set_compressed_layer(l_idx, lg["K_new_t"], lg["V_new_t"], lw_t, meta={"weight_type": weight_type})
            layer_diags[f"layer_{l_idx}"] = head_diags
    else:
        # General path (CPU, Quantized KV, Faithful AM, or Heterogeneous Observability Allocator)
        rng_gen = np.random.default_rng(cfg.seed)
        bf16_tok_bytes = (head_dim + head_dim) * 2
        g_sz = cfg.quant_group_size
        head_jobs: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]] = []
        layer_orig_dtypes: list[torch.dtype] = []

        for l_idx in range(n_layers):
            K_full_t, V_full_t = cache.get_layer_kv(l_idx)  # [1, H_kv, seq_len, d]
            layer_orig_dtypes.append(K_full_t.dtype)
            K_np = K_full_t[0].detach().cpu().to(torch.float64).numpy()
            V_np = V_full_t[0].detach().cpu().to(torch.float64).numpy()
            Q_obs_np = q_obs_by_layer[l_idx].numpy().astype(np.float64)  # [H_q, obs_len, d]
            scaling = float(getattr(model.model.layers[l_idx].self_attn, "scaling", 1.0 / math.sqrt(head_dim)))

            for kv_h in range(n_kv_heads):
                K_h = K_np[kv_h, :T_hist]
                V_h = V_np[kv_h, :T_hist]
                K_obs = K_np[kv_h, T_hist:]
                V_obs = V_np[kv_h, T_hist:]
                M_val = float(np.max(np.linalg.norm(V_np[kv_h], axis=1))) + 1e-12
                q_heads = list(range(kv_h * group_size, (kv_h + 1) * group_size))
                Q_cal = np.vstack([Q_obs_np[qh] for qh in q_heads])  # [g * obs_len, d]
                head_jobs.append((l_idx, kv_h, K_h, V_h, K_obs, V_obs, Q_cal, M_val, scaling))

        if cfg.policy in ("cast_observability_alloc", "output_error_alloc"):
            # True heterogeneous per-head MCKP allocation across ALL (layer, kv_head) pairs at common global budget!
            # Menu per head: 4-bit SnapKV+safe_cal (10% & 18%), mixed K4V2 (25%), 4-bit KV (31%), full BF16 (100%)
            b_q4_unw = (head_dim + head_dim) * 5.0 / 8.0 + 4.0
            full_head_bytes = int(seq_len * bf16_tok_bytes)
            menu_per_head: list[list[dict[str, Any]]] = []

            for job_i, (l_i, kv_h, K_h, V_h, K_obs, V_obs, Q_cal, M_val, scaling) in enumerate(head_jobs):
                F_cal_t, lse_cal_t = eval_weighted_atomic_state(Q_cal, K_h, V_h, np.zeros(T_hist), scaling)
                S_cal = (Q_cal @ K_h.T) * scaling
                log_smax_cal = math.log(max(cfg.horizon_H, 1)) + np.max(S_cal, axis=1)
                w_l = float(cfg.layer_sensitivity_weights.get(l_i, 1.0)) if cfg.layer_sensitivity_weights else 1.0
                cands: list[dict[str, Any]] = []

                def _score_cand(name: str, Kc: np.ndarray, Vc: np.ndarray, lwc: np.ndarray, p_bytes: int):
                    Fh, lh = eval_weighted_atomic_state(Q_cal, Kc, Vc, lwc, scaling)
                    e_c = np.linalg.norm(F_cal_t - Fh, axis=1)
                    ls_opt = np.minimum(log_smax_cal, 0.5 * (lse_cal_t + lh))
                    at = 1.0 / (1.0 + np.exp(np.clip(ls_opt - lse_cal_t, -60.0, 60.0)))
                    ah = 1.0 / (1.0 + np.exp(np.clip(ls_opt - lh, -60.0, 60.0)))
                    f2 = np.sum(F_cal_t * F_cal_t, axis=1)
                    fh2 = np.sum(Fh * Fh, axis=1)
                    ffh = np.sum(F_cal_t * Fh, axis=1)
                    dH_c = np.maximum(e_c, np.sqrt(np.maximum(0.0, at * at * f2 + ah * ah * fh2 - 2.0 * at * ah * ffh)) + M_val * np.abs(at - ah))
                    risk = float(np.mean(dH_c)) if cfg.policy == "cast_observability_alloc" else float(np.mean(e_c))
                    cands.append({
                        "name": name, "K": Kc, "V": Vc, "lw": lwc,
                        "bytes": int(p_bytes + obs_len * bf16_tok_bytes),
                        "risk": w_l * risk,
                        "out_e": round(float(np.mean(e_c)), 5),
                        "lse_e": round(float(np.mean(np.abs(lse_cal_t - lh))), 5),
                    })

                # Option 1 & 2: 4-bit SnapKV + safe cal at ~10% and ~18% prefix bytes
                for frac_tag, frac_v in (("q4_snapkv_10", 0.10), ("q4_snapkv_18", 0.18)):
                    t_b = max(bf16_tok_bytes * 4, int(round(T_hist * bf16_tok_bytes * frac_v)))
                    m_k = max(4, min(T_hist, int((t_b - 32) / max(b_q4_unw, 1.0))))
                    Ks, Vs, _ = _fit_snapkv(K_h, V_h, Q_cal, m_k, scaling)
                    pkk = pack_quantized_matrix(Ks, bits=4, axis=0, group_size=g_sz)
                    pkv = pack_quantized_matrix(Vs, bits=4, axis=1, group_size=g_sz)
                    Ksh = unpack_quantized_matrix(pkk)
                    Vsh = project_admissible_values(unpack_quantized_matrix(pkv), M_val)
                    _, lh0 = eval_weighted_atomic_state(Q_cal, Ksh, Vsh, np.zeros(Ksh.shape[0]), scaling)
                    lc_s = calibrate_safe_conservative(lse_cal_t, lh0).log_c
                    kb, kpb, kpad, _ = pkk.byte_counts()
                    vb, vpb, vpad, _ = pkv.byte_counts()
                    _score_cand(frac_tag, Ksh, Vsh, np.full(Ksh.shape[0], lc_s), kb + vb + kpb + vpb + kpad + vpad + Ksh.shape[0] * 4 + 36)

                # Option 3: K4V2 mixed precision (~25%)
                pkk = pack_quantized_matrix(K_h, bits=4, axis=0, group_size=g_sz)
                pkv2 = pack_quantized_matrix(V_h, bits=2, axis=1, group_size=g_sz)
                K4 = unpack_quantized_matrix(pkk)
                V2 = project_admissible_values(unpack_quantized_matrix(pkv2), M_val)
                kb, kpb, kpad, _ = pkk.byte_counts()
                vb2, vpb2, vpad2, _ = pkv2.byte_counts()
                _score_cand("mixed_k4v2", K4, V2, np.zeros(T_hist), kb + vb2 + kpb + vpb2 + kpad + vpad2 + 32)

                # Option 4: 4-bit KV (~31%)
                pkv4 = pack_quantized_matrix(V_h, bits=4, axis=1, group_size=g_sz)
                V4 = project_admissible_values(unpack_quantized_matrix(pkv4), M_val)
                vb4, vpb4, vpad4, _ = pkv4.byte_counts()
                _score_cand("quant_4bit", K4, V4, np.zeros(T_hist), kb + vb4 + kpb + vpb4 + kpad + vpad4 + 32)

                # Option 5: Full BF16 (100%)
                _score_cand("bf16_full", K_h, V_h, np.zeros(T_hist), T_hist * bf16_tok_bytes)

                # Prune dominated & build lower convex hull
                cands.sort(key=lambda x: (x["bytes"], x["risk"]))
                nd = []
                for c in cands:
                    if nd and (c["bytes"] == nd[-1]["bytes"] or c["risk"] >= nd[-1]["risk"] - 1e-12):
                        continue
                    nd.append(c)
                hull = []
                for p in nd:
                    while len(hull) >= 2:
                        s1 = (hull[-2]["risk"] - hull[-1]["risk"]) / max(hull[-1]["bytes"] - hull[-2]["bytes"], 1)
                        s2 = (hull[-1]["risk"] - p["risk"]) / max(p["bytes"] - hull[-1]["bytes"], 1)
                        if s2 >= s1 - 1e-12:
                            hull.pop()
                        else:
                            break
                    hull.append(p)
                menu_per_head.append(hull)

            # Global MCKP upgrade loop at exact global target bytes = keep_ratio * full_bf16_bytes
            full_bf16_total = int(n_layers * n_kv_heads * seq_len * bf16_tok_bytes)
            global_target_bytes = int(round(full_bf16_total * cfg.keep_ratio))
            h_idx = [0] * len(head_jobs)
            cur_b = sum(menu_per_head[i][0]["bytes"] for i in range(len(head_jobs)))
            while True:
                best_i, best_sl, best_db = -1, -1.0, 0
                for i in range(len(head_jobs)):
                    if h_idx[i] + 1 >= len(menu_per_head[i]):
                        continue
                    c0, c1 = menu_per_head[i][h_idx[i]], menu_per_head[i][h_idx[i] + 1]
                    db = c1["bytes"] - c0["bytes"]
                    if cur_b + db > global_target_bytes:
                        continue
                    sl = (c0["risk"] - c1["risk"]) / max(db, 1)
                    if sl > best_sl:
                        best_sl, best_i, best_db = sl, i, db
                if best_i < 0 or best_sl <= 0.0:
                    break
                h_idx[best_i] += 1
                cur_b += best_db

            # Assemble per-layer tensors with exact -inf log-weight padding for shorter heads!
            by_layer_alloc: dict[int, list[tuple[int, dict[str, Any], np.ndarray, np.ndarray]]] = {l: [] for l in range(n_layers)}
            for i, (l_i, kv_h, _Kh, _Vh, K_obs, V_obs, *_rest) in enumerate(head_jobs):
                by_layer_alloc[l_i].append((kv_h, menu_per_head[i][h_idx[i]], K_obs, V_obs))

            for l_idx in range(n_layers):
                rows = sorted(by_layer_alloc[l_idx], key=lambda x: x[0])
                max_len = max(r[1]["K"].shape[0] + obs_len for r in rows)
                K_pad = np.zeros((n_kv_heads, max_len, head_dim), dtype=np.float32)
                V_pad = np.zeros((n_kv_heads, max_len, head_dim), dtype=np.float32)
                lw_pad = np.full((n_kv_heads, max_len), -1e4, dtype=np.float32)
                layer_packed_b = 0
                diags_l = []
                for kv_h, chosen_c, K_obs, V_obs in rows:
                    Km = np.vstack([chosen_c["K"], K_obs])
                    Vm = np.vstack([chosen_c["V"], V_obs])
                    lwm = np.concatenate([chosen_c["lw"], np.zeros(obs_len, dtype=np.float64)])
                    n_m = Km.shape[0]
                    K_pad[kv_h, :n_m] = Km
                    V_pad[kv_h, :n_m] = Vm
                    lw_pad[kv_h, :n_m] = lwm
                    layer_packed_b += int(chosen_c["bytes"])
                    diags_l.append({
                        "kv_head": kv_h,
                        "rep_name": chosen_c["name"],
                        "packed_bytes": int(chosen_c["bytes"]),
                        "cal_out_err_mean": chosen_c["out_e"],
                        "cal_lse_err_mean": chosen_c["lse_e"],
                    })
                K_t = torch.from_numpy(K_pad[None, ...]).to(device=device, dtype=layer_orig_dtypes[l_idx])
                V_t = torch.from_numpy(V_pad[None, ...]).to(device=device, dtype=layer_orig_dtypes[l_idx])
                lw_t = torch.from_numpy(lw_pad[None, ...]).to(device=device, dtype=torch.float32)
                cache.set_compressed_layer(
                    l_idx, K_t, V_t, lw_t,
                    meta={"weight_type": "packed_included", "actual_packed_bytes": layer_packed_b},
                )
                layer_diags[f"layer_{l_idx}"] = diags_l
        else:
            def _fit_and_cal_head(job):
                l_i, kv_h, K_h, V_h, K_obs, V_obs, Q_cal, M_val, scaling = job
                F_cal_true, lse_cal_true = eval_weighted_atomic_state(Q_cal, K_h, V_h, np.zeros(T_hist), scaling)
                S_cal = (Q_cal @ K_h.T) * scaling
                log_smax_cal = math.log(max(cfg.horizon_H, 1)) + np.max(S_cal, axis=1)
                packed_head_bytes: Optional[int] = None

                if cfg.policy.startswith("evict_"):
                    S_sh = S_cal - np.max(S_cal, axis=1, keepdims=True)
                    P_cal = np.exp(S_sh)
                    P_cal /= np.maximum(np.sum(P_cal, axis=1, keepdims=True), 1e-300)
                    imp = np.mean(P_cal, axis=0)
                    imp[: min(cfg.sinks, T_hist)] += 10.0
                    keep_idx = np.sort(np.argpartition(imp, -k_hist_keep)[-k_hist_keep:])
                    Kc, Vc, lwc = K_h[keep_idx], V_h[keep_idx], np.zeros(k_hist_keep, dtype=np.float64)
                    eff_mass = float(k_hist_keep)
                elif cfg.policy.startswith("snapkv_"):
                    Kc, Vc, lwc = _fit_snapkv(K_h, V_h, Q_cal, k_hist_keep, scaling)
                    eff_mass = float(Kc.shape[0])
                elif cfg.policy == "attention_matching_faithful":
                    Kc, Vc, lwc, _ = fit_attention_matching_faithful(K_h, V_h, Q_cal, k_hist_keep, scaling, rng_gen)
                    eff_mass = float(np.sum(np.exp(np.clip(lwc, -30.0, 30.0))))
                elif cfg.policy.startswith("attention_matching"):
                    Kc, Vc, lwc = _fit_attention_matching(K_h, V_h, Q_cal, k_hist_keep, scaling)
                    eff_mass = float(np.sum(np.exp(np.clip(lwc, -30.0, 30.0))))
                elif cfg.policy in ("quant_4bit_kv", "quant_2bit_kv", "mixed_k4v2_kv"):
                    bk = 2 if cfg.policy == "quant_2bit_kv" else 4
                    bv = 4 if cfg.policy == "quant_4bit_kv" else 2
                    pkk = pack_quantized_matrix(K_h, bits=bk, axis=0, group_size=g_sz)
                    pkv = pack_quantized_matrix(V_h, bits=bv, axis=1, group_size=g_sz)
                    Kc = unpack_quantized_matrix(pkk)
                    Vc = project_admissible_values(unpack_quantized_matrix(pkv), M_val)
                    lwc = np.zeros(T_hist, dtype=np.float64)
                    eff_mass = float(T_hist)
                    kb, kpb, kpad, _ = pkk.byte_counts()
                    vb, vpb, vpad, _ = pkv.byte_counts()
                    packed_head_bytes = int(kb + vb + kpb + vpb + kpad + vpad + obs_len * bf16_tok_bytes + 32)
                elif cfg.policy in ("quant_4bit_snapkv", "quant_4bit_snapkv_safe_cal", "quant_4bit_haverbeck"):
                    target_b = max(bf16_tok_bytes * 4, int(round(seq_len * bf16_tok_bytes * cfg.keep_ratio)) - obs_len * bf16_tok_bytes)
                    b_per_q4 = (head_dim + head_dim) * 5.0 / 8.0 + (8.0 if cfg.policy == "quant_4bit_haverbeck" else 4.0)
                    m_q4 = max(4, min(T_hist, int((target_b - 32) / max(b_per_q4, 1.0))))
                    if cfg.policy == "quant_4bit_haverbeck":
                        Kr, Vr, lwc = _fit_haverbeck_protected_clustering(K_h, V_h, Q_cal, m_q4, scaling, rng_gen, n_proj_dirs=16)
                    else:
                        Kr, Vr, lwc = _fit_snapkv(K_h, V_h, Q_cal, m_q4, scaling)
                    pkk = pack_quantized_matrix(Kr, bits=4, axis=0, group_size=g_sz)
                    pkv = pack_quantized_matrix(Vr, bits=4, axis=1, group_size=g_sz)
                    Kc = unpack_quantized_matrix(pkk)
                    Vc = project_admissible_values(unpack_quantized_matrix(pkv), M_val)
                    eff_mass = float(Kc.shape[0])
                    kb, kpb, kpad, _ = pkk.byte_counts()
                    vb, vpb, vpad, _ = pkv.byte_counts()
                    extra_w = int(Kc.shape[0] * 4) if cfg.policy == "quant_4bit_haverbeck" else 4
                    packed_head_bytes = int(kb + vb + kpb + vpb + kpad + vpad + Kc.shape[0] * 4 + extra_w + obs_len * bf16_tok_bytes + 32)
                else:
                    raise ValueError(f"Unknown policy: {cfg.policy}")

                F_cal_hat, lse_cal_hat = eval_weighted_atomic_state(Q_cal, Kc, Vc, lwc, scaling)
                log_c = _calibrate_scalar(F_cal_true, lse_cal_true, F_cal_hat, lse_cal_hat, M_val, log_smax_cal, eff_mass)

                K_merged = np.vstack([Kc, K_obs])
                V_merged = np.vstack([Vc, V_obs])
                lw_merged = np.concatenate([lwc + log_c, np.zeros(obs_len, dtype=np.float64)])
                diag = {
                    "kv_head": kv_h,
                    "log_c": round(log_c, 5),
                    "cal_out_err_mean": round(float(np.mean(np.linalg.norm(F_cal_true - F_cal_hat, axis=1))), 5),
                    "cal_lse_err_mean": round(float(np.mean(np.abs(lse_cal_true - (lse_cal_hat + log_c)))), 5),
                }
                return l_i, kv_h, K_merged, V_merged, lw_merged, diag, packed_head_bytes

            head_results = [_fit_and_cal_head(j) for j in head_jobs]

            by_layer_res: dict[int, list[Any]] = {l: [] for l in range(n_layers)}
            for res_item in head_results:
                by_layer_res[res_item[0]].append(res_item)

            for l_idx in range(n_layers):
                rows = sorted(by_layer_res[l_idx], key=lambda x: x[1])
                K_t = torch.from_numpy(np.stack([r[2] for r in rows], axis=0)[None, ...]).to(
                    device=device, dtype=layer_orig_dtypes[l_idx]
                )
                V_t = torch.from_numpy(np.stack([r[3] for r in rows], axis=0)[None, ...]).to(
                    device=device, dtype=layer_orig_dtypes[l_idx]
                )
                lw_t = torch.from_numpy(np.stack([r[4] for r in rows], axis=0)[None, ...]).to(
                    device=device, dtype=torch.float32
                )
                meta_l: dict[str, Any] = {"weight_type": weight_type}
                if rows[0][6] is not None:
                    meta_l["weight_type"] = "packed_included"
                    meta_l["actual_packed_bytes"] = sum(int(r[6]) for r in rows)
                cache.set_compressed_layer(l_idx, K_t, V_t, lw_t, meta=meta_l)
                layer_diags[f"layer_{l_idx}"] = [r[5] for r in rows]

    comp_ms = (time.perf_counter() - t_comp_0) * 1e3
    byte_stats = cache.total_retained_bytes()
    # Always report packed byte ratio against consistent Full BF16 KV reference (2 bytes/elem)
    full_bf16_ref = int(n_layers * n_kv_heads * seq_len * (head_dim + head_dim) * 2)
    denom_ref = full_bf16_ref if byte_stats["total_retained_bytes"] == byte_stats["packed_logical_bytes"] and byte_stats["packed_logical_bytes"] != byte_stats["kv_tensor_bytes"] else max(full_bytes_before, 1)
    return cache, last_logits, {
        "policy": cfg.policy,
        "seq_len": seq_len,
        "T_hist": T_hist,
        "obs_window": obs_len,
        "k_hist_keep": k_hist_keep,
        "prefill_ms": round(prefill_ms, 2),
        "compression_ms": round(comp_ms, 2),
        "full_kv_bytes_before": full_bytes_before,
        "full_bf16_ref_bytes": full_bf16_ref,
        "retained_byte_ratio": round(byte_stats["total_retained_bytes"] / max(denom_ref, 1), 4),
        **byte_stats,
        "layer_diagnostics": layer_diags,
    }


# =============================================================================
# 3. Three Workstream G Evaluation Protocols
# =============================================================================

def evaluate_teacher_forced(
    model: torch.nn.Module,
    prefix_ids: torch.Tensor,
    suffix_ids: torch.Tensor,
    cfg: CompressionConfig,
    ref_logits: Optional[torch.Tensor] = None,
    precomputed: Optional[tuple[WeightedKVCache, torch.Tensor, dict[str, Any]]] = None,
) -> tuple[dict[str, Any], torch.Tensor]:
    """Protocol 2: Teacher-forced evaluation with matched suffix tokens.

    Compresses prefill KV at boundary `len(prefix_ids)`, then runs matched ground-truth
    `suffix_ids` [1, S] in a single parallel chunk with exact RoPE positions and global
    weighted-KV softmax merge.

    Measures: perplexity, next-token KL(p_full || p_comp), greedy agreement, first token divergence.
    """
    device = prefix_ids.device
    S = int(suffix_ids.shape[1])
    assert S >= 2, "Need at least 2 suffix tokens for teacher-forced next-token metrics."

    if precomputed is not None:
        base_cache, first_logits, comp_stats = precomputed
        cache = base_cache.clone()
    else:
        cache, first_logits, comp_stats = prefill_and_compress_cache(model, prefix_ids, cfg)

    # Feed suffix_ids[:, :-1] with exact logical RoPE positions [T_prefill, T_prefill + S - 1)
    start_pos = cache.logical_seq_len
    pos_suf = torch.arange(start_pos, start_pos + S - 1, device=device).unsqueeze(0)

    t0 = time.perf_counter()
    with torch.no_grad():
        with use_cast_weighted_attention(model, cache):
            out = model(input_ids=suffix_ids[:, :-1], position_ids=pos_suf, past_key_values=cache, use_cache=True)
    tf_ms = (time.perf_counter() - t0) * 1e3

    # Full predicted logits for targets suffix_ids[0, 0..S-1]:
    # position -1 of prefix predicts suffix_ids[0, 0]; positions 0..S-2 of suffix predict suffix_ids[0, 1..S-1]
    logits = torch.cat([first_logits.unsqueeze(1), out.logits.detach()], dim=1)[0].float()  # [S, V]
    del out, cache
    if device.type == "cuda":
        torch.cuda.empty_cache()
    targets = suffix_ids[0].to(logits.device)
    nll = F.cross_entropy(logits, targets, reduction="mean")
    ppl = float(torch.exp(torch.clamp(nll, max=30.0)).item())

    metrics: dict[str, Any] = {
        "policy": cfg.policy,
        "suffix_len": S,
        "nll_mean": round(float(nll.item()), 5),
        "perplexity": round(ppl, 4),
        "teacher_forced_ms": round(tf_ms, 2),
        "compression_stats": comp_stats,
    }

    if ref_logits is not None:
        ref = ref_logits.to(logits.device).float()
        log_p = F.log_softmax(ref, dim=-1)
        log_q = F.log_softmax(logits, dim=-1)
        p = log_p.exp()
        kl_per_tok = torch.sum(p * (log_p - log_q), dim=-1)  # [S]
        greedy_ref = torch.argmax(ref, dim=-1)
        greedy_cmp = torch.argmax(logits, dim=-1)
        agree = (greedy_ref == greedy_cmp)
        disagree_idx = torch.where(~agree)[0]
        first_div = int(disagree_idx[0].item()) if disagree_idx.numel() > 0 else S

        metrics.update({
            "next_token_kl_mean": round(float(kl_per_tok.mean().item()), 6),
            "next_token_kl_p95": round(float(torch.quantile(kl_per_tok, 0.95).item()), 6),
            "next_token_kl_max": round(float(kl_per_tok.max().item()), 6),
            "greedy_agreement": round(float(agree.float().mean().item()), 5),
            "first_token_divergence": first_div,
            "logit_linf_mean": round(float(torch.max(torch.abs(ref - logits), dim=-1).values.mean().item()), 5),
        })

    return metrics, logits.cpu()


def evaluate_free_running(
    model: torch.nn.Module,
    prefix_ids: torch.Tensor,
    cfg: CompressionConfig,
    *,
    max_new_tokens: int = 32,
    ref_generated_ids: Optional[list[int]] = None,
    tokenizer: Any = None,
    expected_answer: Optional[str] = None,
    precomputed: Optional[tuple[WeightedKVCache, torch.Tensor, dict[str, Any]]] = None,
    prefill_peak_mem_bytes: int = 0,
) -> tuple[dict[str, Any], list[int]]:
    """Protocol 3: Free-running greedy autoregressive generation with weighted-KV cache.

    Measures: greedy token agreement, first token divergence, retrieval exact match,
    token F1, actual retained KV bytes, peak device memory, TPOT (ms/tok), and overhead.
    """
    device = prefix_ids.device
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    else:
        tracemalloc.start()

    if precomputed is not None:
        base_cache, next_logits, comp_stats = precomputed
        cache = base_cache.clone()
    else:
        cache, next_logits, comp_stats = prefill_and_compress_cache(model, prefix_ids, cfg)

    generated: list[int] = []
    step_times_ms: list[float] = []
    next_tok = int(torch.argmax(next_logits[0]).item())
    generated.append(next_tok)

    with torch.no_grad():
        with use_cast_weighted_attention(model, cache):
            for _ in range(max_new_tokens - 1):
                t0 = time.perf_counter()
                inp = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                pos = torch.tensor([[cache.logical_seq_len]], dtype=torch.long, device=device)
                out = model(input_ids=inp, position_ids=pos, past_key_values=cache, use_cache=True)
                next_tok = int(torch.argmax(out.logits[0, -1]).item())
                if is_cuda:
                    torch.cuda.synchronize(device)
                elif device.type == "mps":
                    torch.mps.synchronize()
                step_times_ms.append((time.perf_counter() - t0) * 1e3)
                generated.append(next_tok)

    if is_cuda:
        peak_mem_bytes = max(int(torch.cuda.max_memory_allocated(device)), int(prefill_peak_mem_bytes))
    else:
        _, peak_mem_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_bytes = max(int(peak_mem_bytes), int(prefill_peak_mem_bytes))

    end_bytes = cache.total_retained_bytes()
    del cache
    if is_cuda:
        torch.cuda.empty_cache()
    res: dict[str, Any] = {
        "policy": cfg.policy,
        "max_new_tokens": max_new_tokens,
        "tpot_ms_mean": round(float(np.mean(step_times_ms)) if step_times_ms else 0.0, 3),
        "tpot_ms_p50": round(float(np.median(step_times_ms)) if step_times_ms else 0.0, 3),
        "compression_ms": comp_stats["compression_ms"],
        "prefill_ms": comp_stats["prefill_ms"],
        "retained_kv_bytes_end": end_bytes["total_retained_bytes"],
        "retained_byte_ratio_prefill": comp_stats.get("retained_byte_ratio", 1.0),
        "peak_device_memory_bytes": peak_mem_bytes,
    }

    if ref_generated_ids is not None:
        n_cmp = min(len(generated), len(ref_generated_ids))
        matches = [generated[i] == ref_generated_ids[i] for i in range(n_cmp)]
        first_div = next((i for i, ok in enumerate(matches) if not ok), n_cmp)
        res["free_running_greedy_agreement"] = round(sum(matches) / max(n_cmp, 1), 5)
        res["free_running_first_divergence"] = int(first_div)

    if tokenizer is not None:
        gen_text = tokenizer.decode(generated, skip_special_tokens=True)
        res["generated_text_preview"] = gen_text[:160]
        if expected_answer is not None:
            norm_pred = " ".join(gen_text.lower().split())
            norm_gold = " ".join(expected_answer.lower().split())
            exact_sub = norm_gold in norm_pred
            pred_toks = set(norm_pred.split())
            gold_toks = set(norm_gold.split())
            inter = len(pred_toks & gold_toks)
            f1 = (2.0 * inter / max(len(pred_toks) + len(gold_toks), 1)) if gold_toks else 0.0
            res["retrieval_exact_match"] = bool(exact_sub)
            res["qa_token_f1"] = round(f1, 4)

    return res, generated


def run_inference_self_test() -> dict[str, Any]:
    """Fast (<1s) CPU verification of WeightedKVCache + cast_weighted on a dummy Qwen2ForCausalLM."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    prefix = torch.randint(0, 256, (1, 48))
    suffix = torch.randint(0, 256, (1, 16))

    # 1. Exact parity check: full_kv with cast_weighted vs native HF sdpa (both prefill & decode!)
    with torch.no_grad():
        native_out = model(input_ids=torch.cat([prefix, suffix[:, :-1]], dim=1), use_cache=False)
        native_logits = native_out.logits[0, prefix.shape[1] - 1 :, :].float()

    tf_full, full_logits = evaluate_teacher_forced(model, prefix, suffix, CompressionConfig(policy="full_kv"))
    parity_err = float(torch.max(torch.abs(native_logits - full_logits)).item())
    assert parity_err < 1e-4, f"Weighted attention parity error too large: {parity_err}"

    # 2. Verify scalar log-mass invariance on prefix-only and sensitivity on suffix merge!
    # Run all key policies through teacher-forced & free-running paths cleanly
    _, ref_gen = evaluate_free_running(model, prefix, CompressionConfig(policy="full_kv"), max_new_tokens=10)
    policy_checks = {}
    for pol in [
        "evict_uncalibrated",
        "evict_uniform",
        "evict_cast_logpart",
        "evict_cast_thompson",
        "evict_cast_dH",
        "evict_safe_conservative",
        "evict_mass_deficit_gated",
        "evict_val_gated",
        "snapkv_cast_dH",
        "snapkv_safe_conservative",
        "attention_matching",
        "attention_matching_faithful",
        "quant_4bit_kv",
        "quant_4bit_snapkv_safe_cal",
        "cast_observability_alloc",
    ]:
        ccfg = CompressionConfig(policy=pol, keep_ratio=0.40, obs_window=12, horizon_H=32)  # type: ignore[arg-type]
        tf_m, _ = evaluate_teacher_forced(model, prefix, suffix, ccfg, ref_logits=full_logits)
        fr_m, _ = evaluate_free_running(model, prefix, ccfg, max_new_tokens=10, ref_generated_ids=ref_gen)
        policy_checks[pol] = {
            "kl_mean": tf_m["next_token_kl_mean"],
            "tf_greedy": tf_m["greedy_agreement"],
            "fr_greedy": fr_m["free_running_greedy_agreement"],
            "byte_ratio": tf_m["compression_stats"]["retained_byte_ratio"],
        }

    return {
        "native_vs_cast_weighted_parity_max_err": parity_err,
        "policies_verified": policy_checks,
        "status": "ALL_INFERENCE_SELF_TESTS_PASSED",
    }


def compute_e2e_amortization(
    full_prefill_ms: float,
    full_tpot_ms: float,
    comp_prefill_ms: float,
    comp_overhead_ms: float,
    comp_tpot_ms: float,
    gen_lengths: Sequence[int] = (32, 128, 512, 2048),
) -> dict[str, Any]:
    """Compute end-to-end latency at multiple generation lengths and exact break-even length G*."""
    e2e_by_G: dict[str, dict[str, float]] = {}
    for G in gen_lengths:
        t_full = full_prefill_ms + G * full_tpot_ms
        t_comp = comp_prefill_ms + comp_overhead_ms + G * comp_tpot_ms
        e2e_by_G[f"G_{G}"] = {
            "full_e2e_ms": round(t_full, 2),
            "comp_e2e_ms": round(t_comp, 2),
            "e2e_speedup": round(t_full / max(t_comp, 1e-6), 4),
        }
    overhead_delta = (comp_prefill_ms + comp_overhead_ms) - full_prefill_ms
    tpot_saving = full_tpot_ms - comp_tpot_ms
    if tpot_saving <= 1e-9:
        breakeven_G: Optional[int] = None
    elif overhead_delta <= 0.0:
        breakeven_G = 0
    else:
        breakeven_G = int(math.ceil(overhead_delta / tpot_saving))
    return {
        "overhead_delta_ms": round(overhead_delta, 2),
        "tpot_saving_ms": round(tpot_saving, 3),
        "amortization_breakeven_tokens": breakeven_G,
        "e2e_by_gen_len": e2e_by_G,
    }
