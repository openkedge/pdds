"""Workstream C1: Reproducible Transformer Trace-Capture Toolkit.

Captures pre-RoPE and post-RoPE queries and keys, values, GQA head mappings,
RoPE scaling configurations, causal masks, chunked exact log-partition functions,
and reference pre-o_proj attention outputs without materializing full O(N^2)
attention matrices.

Supports Qwen2.5 (0.5B, 1.5B, 7B) and Llama-3.1 (8B) architectures in
transformers >= 5.x, plus reproducible CPU-compatible synthetic trace generators.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence
import numpy as np
import torch


PINNED_MODELS: dict[str, dict[str, Any]] = {
    "Qwen/Qwen2.5-0.5B-Instruct": {
        "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "family": "qwen2",
        "approx_weights_gb_bf16": 0.99,
        "gated": False,
        "role": "small-model smoke test and local pretrained pilot",
    },
    "Qwen/Qwen2.5-7B-Instruct": {
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "family": "qwen2",
        "approx_weights_gb_bf16": 15.2,
        "gated": False,
        "role": "7B 4K-8K pilot (requires >=24 GB RAM/VRAM and >=20 GB free disk)",
    },
    "meta-llama/Llama-3.1-8B-Instruct": {
        "revision": "0e9e39f249a16976918f6564b8830bc894c89659",
        "family": "llama",
        "approx_weights_gb_bf16": 16.1,
        "gated": True,
        "role": "8B 4K-8K pilot (gated HF token + >=24 GB RAM/VRAM and >=20 GB free disk)",
    },
}


@dataclass
class LayerTrace:
    """Reproducible per-layer attention trace with explicit GQA and RoPE metadata."""

    model_id: str
    revision: str
    transformers_version: str
    layer_idx: int
    seq_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    scaling: float
    rope_config: dict[str, Any]
    position_ids: np.ndarray          # [N]
    q_pre: np.ndarray                 # [H_q, N, d_k] float32
    k_pre: np.ndarray                 # [H_kv, N, d_k] float32
    q_post: np.ndarray                # [H_q, N, d_k] float32
    k_post: np.ndarray                # [H_kv, N, d_k] float32
    v: np.ndarray                     # [H_kv, N, d_v] float32
    o_ref: np.ndarray                 # [H_q, N, d_v] float32
    lse: np.ndarray                   # [H_q, N] float64
    sliding_window: int | None = None
    doc_id: str = "synthetic"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def gqa_group_size(self) -> int:
        assert self.num_q_heads % self.num_kv_heads == 0
        return self.num_q_heads // self.num_kv_heads

    def q_heads_for_kv(self, kv_head: int) -> list[int]:
        g = self.gqa_group_size
        return list(range(kv_head * g, (kv_head + 1) * g))


def _apply_rope_pair(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact HuggingFace Llama/Qwen2 rotate_half RoPE application."""
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    cos_u = cos.unsqueeze(1)  # [B, 1, N, d]
    sin_u = sin.unsqueeze(1)
    q_embed = (q * cos_u) + (rotate_half(q) * sin_u)
    k_embed = (k * cos_u) + (rotate_half(k) * sin_u)
    return q_embed, k_embed


def _chunked_causal_attention_and_lse_cuda(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    scaling: float,
    q_chunk: int = 512,
    k_chunk: int = 1024,
    sliding_window: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """GPU-accelerated exact blockwise streaming causal attention + logsumexp (O(q_chunk * k_chunk) VRAM)."""
    H_q, N, _ = q.shape
    H_kv, _, _ = k.shape
    g = H_q // H_kv
    d_v = v.shape[-1]
    device = torch.device("cuda")

    o_out = np.empty((H_q, N, d_v), dtype=np.float32)
    lse_out = np.empty((H_q, N), dtype=np.float64)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.no_grad():
            for kv_h in range(H_kv):
                K_h = torch.from_numpy(np.ascontiguousarray(k[kv_h], dtype=np.float32)).to(device)
                V_h = torch.from_numpy(np.ascontiguousarray(v[kv_h], dtype=np.float32)).to(device)
                Q_grp = torch.from_numpy(
                    np.ascontiguousarray(q[kv_h * g : (kv_h + 1) * g], dtype=np.float32)
                ).to(device)  # [g, N, d_k]
                o_grp = torch.empty((g, N, d_v), dtype=torch.float32, device=device)
                lse_grp = torch.empty((g, N), dtype=torch.float64, device=device)

                for q0 in range(0, N, q_chunk):
                    q1 = min(N, q0 + q_chunk)
                    bq = q1 - q0
                    Q_blk = Q_grp[:, q0:q1, :]  # [g, bq, d_k]
                    q_pos = torch.arange(q0, q1, device=device)[:, None]  # [bq, 1]

                    m_run = torch.full((g, bq), -float("inf"), dtype=torch.float32, device=device)
                    l_run = torch.zeros((g, bq), dtype=torch.float32, device=device)
                    acc = torch.zeros((g, bq, d_v), dtype=torch.float32, device=device)

                    k_start_global = max(0, q0 - sliding_window + 1) if sliding_window is not None else 0
                    for k0 in range(k_start_global, q1, k_chunk):
                        k1 = min(q1, k0 + k_chunk)
                        K_blk = K_h[k0:k1]  # [bk, d_k]
                        V_blk = V_h[k0:k1]  # [bk, d_v]

                        scores = torch.matmul(Q_blk, K_blk.T) * scaling  # [g, bq, bk]
                        need_mask = (k1 > q0) or (sliding_window is not None)
                        if need_mask:
                            k_pos = torch.arange(k0, k1, device=device)[None, :]
                            mask = k_pos <= q_pos
                            if sliding_window is not None:
                                mask = mask & ((q_pos - k_pos) < sliding_window)
                            if not bool(mask.any()):
                                continue
                            scores = scores.masked_fill(~mask.unsqueeze(0), -float("inf"))

                        blk_max = scores.max(dim=-1).values  # [g, bq]
                        new_m = torch.maximum(m_run, blk_max)
                        valid = torch.isfinite(new_m)
                        alpha_old = torch.where(
                            valid & torch.isfinite(m_run),
                            torch.exp(m_run - new_m),
                            torch.zeros_like(m_run),
                        )
                        exp_s = torch.exp(scores - new_m.unsqueeze(-1))
                        if need_mask:
                            exp_s = torch.where(mask.unsqueeze(0), exp_s, torch.zeros_like(exp_s))

                        l_run = l_run * alpha_old + exp_s.sum(dim=-1)
                        acc = acc * alpha_old.unsqueeze(-1) + torch.matmul(exp_s, V_blk)
                        m_run = new_m

                    o_grp[:, q0:q1, :] = acc / l_run.clamp_min(1e-30).unsqueeze(-1)
                    lse_grp[:, q0:q1] = m_run.to(torch.float64) + torch.log(l_run.to(torch.float64).clamp_min(1e-300))

                o_out[kv_h * g : (kv_h + 1) * g] = o_grp.cpu().numpy()
                lse_out[kv_h * g : (kv_h + 1) * g] = lse_grp.cpu().numpy()
                del K_h, V_h, Q_grp, o_grp, lse_grp
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    return o_out, lse_out


def chunked_causal_attention_and_lse(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    scaling: float,
    q_chunk: int = 128,
    k_chunk: int = 256,
    sliding_window: int | None = None,
    use_gpu: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact chunked causal attention replay and log-partition computation.

    Never materializes the full N x N attention matrix. Handles GQA explicitly
    when H_q is a positive integer multiple of H_kv. Automatically uses CUDA
    when available for large sequences (N >= 512) while keeping bounded VRAM.

    Args:
        q: [H_q, N, d_k]
        k: [H_kv, N, d_k]
        v: [H_kv, N, d_v]
        scaling: 1 / sqrt(d_k)
        q_chunk: query block size
        k_chunk: key block size
        sliding_window: optional sliding window length (None = full causal)
        use_gpu: force GPU (True), CPU (False), or auto (None)

    Returns:
        o_replay: [H_q, N, d_v] float32
        lse:      [H_q, N] float64 exact log sum_{j <= t} exp(scaling * q_t^T k_j)
    """
    H_q, N, _ = q.shape
    H_kv, N_k, _ = k.shape
    assert N == N_k and H_q % H_kv == 0

    run_cuda = (
        torch.cuda.is_available() and (H_q * N * N >= 1_000_000)
        if use_gpu is None
        else (use_gpu and torch.cuda.is_available())
    )
    if run_cuda:
        return _chunked_causal_attention_and_lse_cuda(
            q,
            k,
            v,
            scaling,
            q_chunk=max(q_chunk, 512),
            k_chunk=max(k_chunk, 1024),
            sliding_window=sliding_window,
        )

    g = H_q // H_kv
    d_v = v.shape[-1]

    o_out = np.zeros((H_q, N, d_v), dtype=np.float64)
    lse_out = np.full((H_q, N), -np.inf, dtype=np.float64)

    for kv_h in range(H_kv):
        K_h = k[kv_h].astype(np.float64, copy=False)  # [N, d_k]
        V_h = v[kv_h].astype(np.float64, copy=False)  # [N, d_v]
        for q_h in range(kv_h * g, (kv_h + 1) * g):
            Q_h = q[q_h].astype(np.float64, copy=False)  # [N, d_k]
            for q0 in range(0, N, q_chunk):
                q1 = min(N, q0 + q_chunk)
                Q_blk = Q_h[q0:q1]  # [bq, d_k]
                q_pos = np.arange(q0, q1)[:, None]  # [bq, 1]

                m_run = np.full((q1 - q0,), -np.inf, dtype=np.float64)
                l_run = np.zeros((q1 - q0,), dtype=np.float64)
                acc = np.zeros((q1 - q0, d_v), dtype=np.float64)

                # Causal bound: only keys j < q1 can ever be visible to queries in [q0, q1)
                k_start_global = 0
                if sliding_window is not None:
                    k_start_global = max(0, q0 - sliding_window + 1)

                for k0 in range(k_start_global, q1, k_chunk):
                    k1 = min(q1, k0 + k_chunk)
                    K_blk = K_h[k0:k1]  # [bk, d_k]
                    V_blk = V_h[k0:k1]  # [bk, d_v]
                    k_pos = np.arange(k0, k1)[None, :]  # [1, bk]

                    scores = (Q_blk @ K_blk.T) * scaling  # [bq, bk]
                    mask = k_pos <= q_pos
                    if sliding_window is not None:
                        mask = mask & ((q_pos - k_pos) < sliding_window)
                    if not np.any(mask):
                        continue
                    scores = np.where(mask, scores, -np.inf)

                    blk_max = np.max(scores, axis=1)  # [bq]
                    new_m = np.maximum(m_run, blk_max)
                    # Guard against rows where blk_max == -inf
                    valid = np.isfinite(new_m)
                    alpha_old = np.where(valid & np.isfinite(m_run), np.exp(m_run - new_m), 0.0)
                    exp_s = np.where(mask, np.exp(scores - new_m[:, None]), 0.0)

                    l_run = l_run * alpha_old + np.sum(exp_s, axis=1)
                    acc = acc * alpha_old[:, None] + exp_s @ V_blk
                    m_run = new_m

                o_out[q_h, q0:q1] = acc / l_run[:, None]
                lse_out[q_h, q0:q1] = m_run + np.log(l_run)

    return o_out.astype(np.float32), lse_out


def validate_trace_replay(trace: LayerTrace, q_chunk: int = 128, k_chunk: int = 256) -> dict[str, float]:
    """Validate chunked streaming replay against captured native model attention output."""
    o_replay, lse_replay = chunked_causal_attention_and_lse(
        trace.q_post,
        trace.k_post,
        trace.v,
        trace.scaling,
        q_chunk=q_chunk,
        k_chunk=k_chunk,
        sliding_window=trace.sliding_window,
    )
    diff = np.abs(o_replay - trace.o_ref)
    rel_l2 = np.linalg.norm(o_replay - trace.o_ref, axis=-1) / (
        np.linalg.norm(trace.o_ref, axis=-1) + 1e-12
    )
    lse_diff = float(np.max(np.abs(lse_replay - trace.lse)))
    return {
        "max_abs_err": float(np.max(diff)),
        "mean_abs_err": float(np.mean(diff)),
        "p99_abs_err": float(np.quantile(diff, 0.99)),
        "max_rel_l2_err": float(np.max(rel_l2)),
        "mean_rel_l2_err": float(np.mean(rel_l2)),
        "lse_max_abs_err": lse_diff,
    }


def _extract_rope_config(config: Any) -> dict[str, Any]:
    rope_params = getattr(config, "rope_parameters", None)
    rope_scaling = getattr(config, "rope_scaling", None)
    rope_theta = getattr(config, "rope_theta", None)
    return {
        "rope_theta": rope_theta,
        "rope_scaling": rope_scaling,
        "rope_parameters": rope_params,
        "max_position_embeddings": getattr(config, "max_position_embeddings", None),
        "sliding_window": getattr(config, "sliding_window", None),
        "layer_types": getattr(config, "layer_types", None),
    }


def load_model_and_tokenizer_with_rope(
    model_id: str,
    *,
    revision: str | None = None,
    max_length: int = 4096,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    attn_implementation: str = "sdpa",
    rope_scaling_mode: str = "auto",
) -> tuple[Any, Any, str | None]:
    """Load pretrained causal LM & tokenizer with model-appropriate long-context RoPE scaling.

    - Qwen/Qwen2.5-7B-Instruct native context is 32,768; for max_length > 32768 with
      rope_scaling_mode in {"auto", "yarn"}, applies Qwen2.5's official YaRN config
      (factor=4.0, original_max_position_embeddings=32768 -> 131,072).
    - meta-llama/Llama-3.1-8B-Instruct ships natively with llama3 RoPE scaling up to 131,072.
    """
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if revision is None and model_id in PINNED_MODELS:
        revision = PINNED_MODELS[model_id]["revision"]

    config = AutoConfig.from_pretrained(model_id, revision=revision)
    model_type = getattr(config, "model_type", "")
    native_max_pos = int(getattr(config, "max_position_embeddings", 32768))

    if rope_scaling_mode == "yarn" or (
        rope_scaling_mode == "auto" and model_type == "qwen2" and max_length > native_max_pos
    ):
        factor = max(2.0, min(4.0, float(math.ceil(max_length / max(native_max_pos, 1)))))
        yarn_cfg = {
            "rope_type": "yarn",
            "factor": factor,
            "original_max_position_embeddings": native_max_pos,
        }
        # Support both transformers 4.x (`rope_scaling`) and 5.x (`rope_parameters`)
        if hasattr(config, "rope_parameters") and isinstance(config.rope_parameters, dict):
            rp = dict(config.rope_parameters)
            rp.update(yarn_cfg)
            config.rope_parameters = rp
        config.rope_scaling = yarn_cfg
        config.max_position_embeddings = max(native_max_pos, int(native_max_pos * factor))

    import transformers

    dtype_kwarg = (
        {"dtype": dtype}
        if int(transformers.__version__.split(".")[0]) >= 5
        else {"torch_dtype": dtype}
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        config=config,
        attn_implementation=attn_implementation,
        **dtype_kwarg,
    )
    model.to(device)
    model.eval()
    return model, tokenizer, revision


def capture_pretrained_traces(
    model_id: str,
    text: str,
    layer_indices: Sequence[int],
    *,
    revision: str | None = None,
    max_length: int = 1024,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    doc_id: str = "doc0",
    attn_implementation: str = "sdpa",
    rope_scaling_mode: str = "auto",
) -> tuple[list[LayerTrace], dict[str, Any]]:
    """Run a single forward pass and capture exact pre/post-RoPE Q, K, V, LSE, and O_ref."""
    import transformers

    model, tokenizer, revision = load_model_and_tokenizer_with_rope(
        model_id,
        revision=revision,
        max_length=max_length,
        device=device,
        dtype=dtype,
        attn_implementation=attn_implementation,
        rope_scaling_mode=rope_scaling_mode,
    )
    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )
    input_ids = enc["input_ids"].to(device)
    seq_len = int(input_ids.shape[1])

    config = model.config
    num_q_heads = int(config.num_attention_heads)
    num_kv_heads = int(getattr(config, "num_key_value_heads", num_q_heads))
    head_dim = int(getattr(config, "head_dim", config.hidden_size // num_q_heads))
    rope_cfg = _extract_rope_config(config)

    captured: dict[int, dict[str, Any]] = {int(l): {} for l in layer_indices}
    handles = []

    decoder_layers = model.model.layers
    for l_idx in layer_indices:
        l_idx = int(l_idx)
        attn = decoder_layers[l_idx].self_attn

        def make_attn_pre_hook(idx: int):
            def pre_hook(_mod, args, kwargs):
                pe = kwargs.get("position_embeddings", None)
                if pe is None and len(args) >= 2:
                    pe = args[1]
                if pe is not None:
                    cos, sin = pe
                    captured[idx]["cos"] = cos.detach().to("cpu")
                    captured[idx]["sin"] = sin.detach().to("cpu")
                captured[idx]["scaling"] = float(getattr(_mod, "scaling", 1.0 / math.sqrt(head_dim)))
                captured[idx]["sliding_window"] = getattr(_mod, "sliding_window", None)
            return pre_hook

        def make_proj_hook(idx: int, key: str):
            def hook(_mod, _inp, out):
                captured[idx][key] = out.detach().to("cpu")
            return hook

        def make_oproj_pre_hook(idx: int):
            def pre_hook(_mod, inp):
                # inp[0] has shape [B, N, H_q * d_v] BEFORE o_proj
                captured[idx]["o_ref"] = inp[0].detach().to("cpu", torch.float32)
            return pre_hook

        handles.append(attn.register_forward_pre_hook(make_attn_pre_hook(l_idx), with_kwargs=True))
        handles.append(attn.q_proj.register_forward_hook(make_proj_hook(l_idx, "q_raw")))
        handles.append(attn.k_proj.register_forward_hook(make_proj_hook(l_idx, "k_raw")))
        handles.append(attn.v_proj.register_forward_hook(make_proj_hook(l_idx, "v_raw")))
        handles.append(attn.o_proj.register_forward_pre_hook(make_oproj_pre_hook(l_idx)))

    import inspect
    fwd_params = inspect.signature(model.forward).parameters
    extra_fwd: dict[str, Any] = {}
    if "logits_to_keep" in fwd_params:
        extra_fwd["logits_to_keep"] = 1
    elif "num_logits_to_keep" in fwd_params:
        extra_fwd["num_logits_to_keep"] = 1

    with torch.no_grad():
        _ = model(input_ids=input_ids, use_cache=False, **extra_fwd)

    for h in handles:
        h.remove()

    # Release model weights from GPU immediately so GPU-accelerated replay has full VRAM
    del model
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    position_ids = np.arange(seq_len, dtype=np.int64)
    traces: list[LayerTrace] = []
    for l_idx in layer_indices:
        l_idx = int(l_idx)
        d = captured[l_idx]
        # Reshape [1, N, H * d] -> [1, H, N, d] and apply RoPE in the model's native dtype
        # so q_post/k_post match the exact rotated tensors fed into attention (critical in bf16/fp16).
        q_pre_t = d["q_raw"].view(1, seq_len, num_q_heads, head_dim).transpose(1, 2)
        k_pre_t = d["k_raw"].view(1, seq_len, num_kv_heads, head_dim).transpose(1, 2)
        v_t = d["v_raw"].view(1, seq_len, num_kv_heads, head_dim).transpose(1, 2).to(torch.float32)
        q_post_t, k_post_t = _apply_rope_pair(q_pre_t, k_pre_t, d["cos"], d["sin"])

        # o_ref was [1, N, H_q * head_dim] -> [H_q, N, head_dim]
        o_ref_t = d["o_ref"].view(1, seq_len, num_q_heads, head_dim).transpose(1, 2)

        q_pre = q_pre_t[0].to(torch.float32).numpy()
        k_pre = k_pre_t[0].to(torch.float32).numpy()
        q_post = q_post_t[0].to(torch.float32).numpy()
        k_post = k_post_t[0].to(torch.float32).numpy()
        v_arr = v_t[0].numpy()
        o_ref = o_ref_t[0].numpy()
        scaling = d["scaling"]
        sw = d["sliding_window"]

        o_replay, lse = chunked_causal_attention_and_lse(
            q_post, k_post, v_arr, scaling, sliding_window=sw
        )

        tr = LayerTrace(
            model_id=model_id,
            revision=revision or "unpinned",
            transformers_version=transformers.__version__,
            layer_idx=l_idx,
            seq_len=seq_len,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            scaling=scaling,
            rope_config=rope_cfg,
            position_ids=position_ids,
            q_pre=q_pre,
            k_pre=k_pre,
            q_post=q_post,
            k_post=k_post,
            v=v_arr,
            o_ref=o_ref,
            lse=lse,
            sliding_window=sw,
            doc_id=doc_id,
            extra={
                "replay_max_abs_err": float(np.max(np.abs(o_replay - o_ref))),
                "replay_mean_abs_err": float(np.mean(np.abs(o_replay - o_ref))),
                "dtype": str(dtype),
                "device": device,
            },
        )
        traces.append(tr)

    meta = {
        "model_id": model_id,
        "revision": revision,
        "transformers_version": transformers.__version__,
        "seq_len": seq_len,
        "num_layers_total": int(config.num_hidden_layers),
        "num_q_heads": num_q_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "rope_config": rope_cfg,
        "dtype": str(dtype),
        "device": device,
        "attn_implementation": attn_implementation,
    }
    return traces, meta


def generate_synthetic_suite(
    seed: int = 20261207,
    seq_len: int = 512,
    head_dim: int = 64,
    num_q_heads: int = 4,
    num_kv_heads: int = 1,
) -> list[LayerTrace]:
    """Generate 4 canonical CPU-compatible synthetic attention traces for stress-testing.

    Regimes:
      0: sink_plus_smooth      - 2 sinks + 4 tight low-radius background clusters (hybrid-friendly)
      1: heavy_tail_hybrid     - 2 sinks + 16 selective sparse keys + clustered moderate-radius bg
      2: delayed_needle_shift  - 8 dormant needles near-zero on prefix, sharply retrieved on suffix
      3: low_coherence_hard    - high-rank spherical/Rademacher dictionary (hard A3 barrier regime)
    """
    rng = np.random.default_rng(seed)
    scaling = 1.0 / math.sqrt(head_dim)
    pos = np.arange(seq_len, dtype=np.int64)
    traces: list[LayerTrace] = []

    def make_trace(regime_name: str, layer_idx: int, Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> LayerTrace:
        o_ref, lse = chunked_causal_attention_and_lse(Q, K, V, scaling)
        return LayerTrace(
            model_id=f"synthetic/{regime_name}",
            revision=f"seed-{seed}",
            transformers_version="synthetic",
            layer_idx=layer_idx,
            seq_len=seq_len,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            scaling=scaling,
            rope_config={"rope_theta": None, "synthetic": True, "regime": regime_name},
            position_ids=pos,
            q_pre=Q.astype(np.float32),
            k_pre=K.astype(np.float32),
            q_post=Q.astype(np.float32),
            k_post=K.astype(np.float32),
            v=V.astype(np.float32),
            o_ref=o_ref,
            lse=lse,
            doc_id=regime_name,
        )

    # Regime 0: sink_plus_smooth (optimistic hybrid regime)
    Q0 = np.zeros((num_q_heads, seq_len, head_dim), dtype=np.float32)
    K0 = np.zeros((num_kv_heads, seq_len, head_dim), dtype=np.float32)
    V0 = rng.normal(0.0, 1.0 / math.sqrt(head_dim), size=(num_kv_heads, seq_len, head_dim)).astype(np.float32)
    # 4 cluster centers in 4D subspace + 2 sinks
    centers = rng.normal(0.0, 1.5, size=(4, head_dim))
    centers[:, 4:] *= 0.05
    sink_dir = np.zeros(head_dim)
    sink_dir[0] = 6.0
    for j in range(seq_len):
        if j < 2:
            K0[0, j] = sink_dir + rng.normal(0.0, 0.05, size=head_dim)
        else:
            c = centers[j % 4]
            # Tight residual radius (~0.15)
            K0[0, j] = c + rng.normal(0.0, 0.03, size=head_dim)
    for h in range(num_q_heads):
        q_base = sink_dir * (1.5 + 0.2 * h) + centers[h % 4] * 1.2
        Q0[h] = q_base[None, :] + rng.normal(0.0, 0.35, size=(seq_len, head_dim))
        Q0[h, :, 8:] *= 0.1
    traces.append(make_trace("sink_plus_smooth", 0, Q0, K0, V0))

    # Regime 1: heavy_tail_hybrid (sinks + 16 recurring selective keys + moderate clustered bg)
    Q1 = np.zeros((num_q_heads, seq_len, head_dim), dtype=np.float32)
    K1 = np.zeros((num_kv_heads, seq_len, head_dim), dtype=np.float32)
    V1 = rng.normal(0.0, 1.0 / math.sqrt(head_dim), size=(num_kv_heads, seq_len, head_dim)).astype(np.float32)
    bg_centers = rng.normal(0.0, 1.0, size=(8, head_dim))
    bg_centers[:, 8:] *= 0.15
    # 16 selective keys spread in first half
    sel_positions = np.linspace(4, seq_len // 2 - 4, 16, dtype=int)
    sel_dirs = rng.normal(0.0, 1.0, size=(16, head_dim))
    sel_dirs /= np.linalg.norm(sel_dirs, axis=1, keepdims=True)
    for j in range(seq_len):
        if j < 2:
            K1[0, j] = sink_dir * 1.1
        elif j in sel_positions:
            idx = int(np.where(sel_positions == j)[0][0])
            K1[0, j] = sel_dirs[idx] * 9.0
            V1[0, j] = rng.normal(0.0, 3.0 / math.sqrt(head_dim), size=head_dim)
        else:
            K1[0, j] = bg_centers[j % 8] + rng.normal(0.0, 0.25, size=head_dim)
    for h in range(num_q_heads):
        for t in range(seq_len):
            if t % 7 == h % 7:
                idx = (t // 7 + h) % 16
                Q1[h, t] = sel_dirs[idx] * 8.5 + rng.normal(0.0, 0.4, size=head_dim)
            else:
                Q1[h, t] = sink_dir * 0.9 + bg_centers[(t + h) % 8] * 1.4 + rng.normal(0.0, 0.6, size=head_dim)
    traces.append(make_trace("heavy_tail_hybrid", 1, Q1, K1, V1))

    # Regime 2: delayed_needle_shift (C4 stress test: needles silent before T_cut, retrieved after!)
    T_cut = seq_len // 2
    Q2 = np.zeros((num_q_heads, seq_len, head_dim), dtype=np.float32)
    K2 = np.zeros((num_kv_heads, seq_len, head_dim), dtype=np.float32)
    V2 = rng.normal(0.0, 1.0 / math.sqrt(head_dim), size=(num_kv_heads, seq_len, head_dim)).astype(np.float32)
    # Prefix queries live in dims 0..15; delayed needles live in orthogonal dims 16..31!
    needle_pos = np.linspace(10, T_cut - 10, 12, dtype=int)
    needle_dirs = np.zeros((12, head_dim))
    for i in range(12):
        needle_dirs[i, 16 + i] = 1.0
    bg_sub = rng.normal(0.0, 1.0, size=(seq_len, head_dim))
    bg_sub[:, 16:] = 0.0
    for j in range(seq_len):
        if j < 2:
            K2[0, j, 0] = 6.5
        elif j in needle_pos:
            idx = int(np.where(needle_pos == j)[0][0])
            K2[0, j] = needle_dirs[idx] * 10.0  # orthogonal to all prefix queries!
            V2[0, j] = -np.ones(head_dim) * (2.0 / math.sqrt(head_dim))
        else:
            K2[0, j] = bg_sub[j] * 0.8
    for h in range(num_q_heads):
        for t in range(seq_len):
            if t < T_cut:
                # Prefix queries have ZERO component in dims 16..31!
                q = rng.normal(0.0, 1.2, size=head_dim)
                q[0] += 3.0
                q[16:] = 0.0
                Q2[h, t] = q
            else:
                # Future queries retrieve the dormant needles!
                if (t - T_cut) % 3 == 0:
                    idx = ((t - T_cut) // 3 + h) % 12
                    Q2[h, t] = needle_dirs[idx] * 9.5 + rng.normal(0.0, 0.3, size=head_dim)
                else:
                    q = rng.normal(0.0, 1.2, size=head_dim)
                    q[0] += 3.0
                    q[16:] *= 0.2
                    Q2[h, t] = q
    traces.append(make_trace("delayed_needle_shift", 2, Q2, K2, V2))

    # Regime 3: low_coherence_hard (A3 barrier: many independently addressable positions in d_k=64)
    Q3 = np.zeros((num_q_heads, seq_len, head_dim), dtype=np.float32)
    K3 = np.zeros((num_kv_heads, seq_len, head_dim), dtype=np.float32)
    V3 = rng.normal(0.0, 1.0 / math.sqrt(head_dim), size=(num_kv_heads, seq_len, head_dim)).astype(np.float32)
    # Random unit vectors on S^{d-1} scaled to norm sqrt(rho * sqrt(d)) so q^T k / sqrt(d) ~ rho = 9
    scale_vec = math.sqrt(9.5 * math.sqrt(head_dim))
    U_keys = rng.normal(0.0, 1.0, size=(seq_len, head_dim))
    U_keys /= np.linalg.norm(U_keys, axis=1, keepdims=True)
    K3[0] = (U_keys * scale_vec).astype(np.float32)
    for h in range(num_q_heads):
        for t in range(seq_len):
            # Query targets an earlier key j <= t (causal retrieval across full history)
            target_j = (t * 37 + h * 13) % (t + 1)
            Q3[h, t] = (U_keys[target_j] * scale_vec + rng.normal(0.0, 0.3, size=head_dim)).astype(np.float32)
    traces.append(make_trace("low_coherence_hard", 3, Q3, K3, V3))

    return traces
