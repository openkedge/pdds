#!/usr/bin/env python3
"""Matched-Byte Live Comparison: Online AOD vs. Attention Matching (Official & Local Faithful).

Evaluates on the IDENTICAL causal timeline (prefix [0, N-49], exact BF16 tail [N-112, N-49],
disjoint held-out suffix [N-48, N-1]), IDENTICAL 25% physical byte budget, and IDENTICAL
47-token post-compression KL (`KL_47`) and untruncated task EM / official LongBench metrics:
  - `full_kv`: uncompressed BF16 reference
  - `online_outerr`: Online Current-Output-Error (8-tier PackedCASTQuantCache, <=25% B)
  - `online_aod`: Online AOD (8-tier PackedCASTQuantCache, <=25% B)
  - `attention_matching_local`: Local faithful multi-pass Attention Matching (matched 25% B,
    accounting for 4*d BF16 KV bytes + 4 B fp32 log-weight beta per compacted slot)
  - `attention_matching_official` (optional via `--official-compaction-repo <path>`):
    Invokes the official `adamzweiger/compaction` repository (`AM-HighestAttnKeys`) at
    exact matched physical bytes.

Example CUDA 7B/8B 4K/8K usage:
  git clone https://github.com/adamzweiger/compaction external/compaction
  python -B scripts/run_official_attention_matching_eval.py \
      --model Qwen/Qwen2.5-7B-Instruct --max-length 4096 --n-prompts 25 \
      --benchmark-source hybrid --official-compaction-repo external/compaction \
      --out output/pass3/am_official_qwen7b_4096.json
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Iterator, Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_pub1_artifacts import paired_full_stats
from cast3.benchmarks_p5 import (
    build_ruler_benchmark_suite,
    load_longbench_or_ruler_suite,
    official_longbench_max_new_tokens,
    score_longbench_official,
    score_task_response,
)
from cast3.eval_corpus import format_verified_eval_prompt
from cast3.matched_byte_bench import fit_attention_matching_faithful
from cast3.pass3_allocator_and_baselines import (
    build_packed_cache_from_base_state,
    capture_prefill_base_state,
    profile_all_heads_from_base_state,
)
from run_pass3_p5_live_quality import eval_from_prepared_cache, measure_calibration_depth_weights


def _get_dtype(s: str) -> torch.dtype:
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[s]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


class WeightedCompactedCache(DynamicCache):
    """DynamicCache holding per-head compacted (K, V, log_beta) + exact unsealed tail.

    Maintains `logical_seq_len` equal to the true original sequence length so RoPE positions
    on future suffix/decode tokens stay exact, while physically storing only `M_comp + L_tail`
    slots per KV head.
    """

    def __init__(self, config: Any, logical_seq_len: int, log_betas: dict[int, torch.Tensor]) -> None:
        try:
            super().__init__(config=config)
        except TypeError:
            super().__init__()
        self._logical_len = int(logical_seq_len)
        self.log_betas = log_betas  # layer_idx -> [1, H_kv, M_comp] float32

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        return int(self._logical_len)

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        idx = 0 if layer_idx is None else int(layer_idx)
        phys_len = self._phys_len(idx)
        return int(phys_len + query_length), 0

    def _phys_len(self, layer_idx: int) -> int:
        if hasattr(self, "layers"):
            if layer_idx >= len(self.layers):
                return 0
            k = getattr(self.layers[layer_idx], "keys", None)
            return int(k.shape[-2]) if isinstance(k, torch.Tensor) and k.numel() > 0 else 0
        if layer_idx >= len(self.key_cache):
            return 0
        return int(self.key_cache[layer_idx].shape[-2])

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs: Optional[dict[str, Any]] = None, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx == 0:
            self._logical_len += int(key_states.shape[-2])
        if cache_kwargs is not None:
            return super().update(key_states, value_states, layer_idx, cache_kwargs)
        return super().update(key_states, value_states, layer_idx, **kwargs)


_ACTIVE_WEIGHTED_CACHE: Optional[WeightedCompactedCache] = None


def _weighted_compacted_sdpa_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    is_causal: Optional[bool] = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    cache = _ACTIVE_WEIGHTED_CACHE
    layer_idx = getattr(module, "layer_idx", None)
    num_q = int(query.shape[1])
    num_kv = int(key.shape[1])
    q_len = int(query.shape[2])
    kv_len = int(key.shape[2])
    scale = (1.0 / math.sqrt(query.shape[-1])) if scaling is None else float(scaling)

    if num_q != num_kv:
        rep = num_q // num_kv
        k_exp = key.repeat_interleave(rep, dim=1)
        v_exp = value.repeat_interleave(rep, dim=1)
    else:
        k_exp, v_exp = key, value

    bias = torch.zeros((query.shape[0], num_q, q_len, kv_len), dtype=torch.float32, device=query.device)
    if cache is not None and layer_idx is not None and layer_idx in cache.log_betas:
        lb = cache.log_betas[layer_idx]  # [1, H_kv, M_comp]
        m_comp = int(lb.shape[-1])
        lb_exp = lb.repeat_interleave(num_q // num_kv, dim=1) if num_q != num_kv else lb
        bias[:, :, :, :m_comp] = lb_exp.unsqueeze(2)

    if q_len > 1:
        # Bottom-right causal mask for suffix tokens attending to compacted history + tail + causal suffix
        past_len = kv_len - q_len
        q_pos = torch.arange(q_len, device=query.device).unsqueeze(1)
        k_pos = torch.arange(kv_len, device=query.device).unsqueeze(0)
        future_mask = k_pos > (past_len + q_pos)
        bias = bias.masked_fill(future_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

    attn_out = F.scaled_dot_product_attention(
        query.to(torch.float32),
        k_exp.to(torch.float32),
        v_exp.to(torch.float32),
        attn_mask=bias,
        dropout_p=0.0,
        is_causal=False,
        scale=scale,
    ).to(query.dtype)
    return attn_out.transpose(1, 2).contiguous(), None


@contextmanager
def use_weighted_compacted_attention(model: torch.nn.Module, cache: WeightedCompactedCache) -> Iterator[None]:
    global _ACTIVE_WEIGHTED_CACHE
    name = "_cast3_weighted_compacted_sdpa"
    ALL_ATTENTION_FUNCTIONS[name] = _weighted_compacted_sdpa_attention
    prev_impl = getattr(model.config, "_attn_implementation", None)
    prev_cache = _ACTIVE_WEIGHTED_CACHE
    _ACTIVE_WEIGHTED_CACHE = cache
    model.config._attn_implementation = name
    try:
        yield
    finally:
        _ACTIVE_WEIGHTED_CACHE = prev_cache
        if prev_impl is not None:
            model.config._attn_implementation = prev_impl


_OFFICIAL_AM_ALGO_CACHE: dict[str, Any] = {}


def _try_official_compaction_head(
    official_repo_path: Path,
    K_h: torch.Tensor,
    V_h: torch.Tensor,
    Q_ref: torch.Tensor,
    m_keep: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Invoke official `adamzweiger/compaction` per-head Attention Matching (`HighestAttentionKeysCompaction`).

    Calls `HighestAttentionKeysCompaction.compute_compacted_cache(K, V, queries, t=m_keep)`
    with the repository's official RMS/NNLS/LSQ configuration (`evaluation/configs/algorithms/highest_attention_keys.py`).
    """
    repo_str = str(official_repo_path.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    algo = _OFFICIAL_AM_ALGO_CACHE.get(repo_str)
    if algo is None:
        import importlib

        last_err: Optional[Exception] = None
        for mod_name, cls_name in (
            ("compaction.algorithms.highest_attention_keys", "HighestAttentionKeysCompaction"),
            ("compaction.compaction_methods.highest_attention_keys", "HighestAttentionKeysCompaction"),
        ):
            try:
                mod = importlib.import_module(mod_name)
                cls = getattr(mod, cls_name)
                try:
                    algo = cls(
                        score_method="rms",
                        nnls_iters=2,
                        nnls_lower_bound=math.exp(-3),
                        nnls_upper_bound=math.exp(3),
                        c2_method="lsq",
                        c2_ridge_lambda=1e-3,
                        c2_solver="cholesky",
                        c2_ridge_scale="frobenius",
                    )
                except TypeError:
                    algo = cls()
                _OFFICIAL_AM_ALGO_CACHE[repo_str] = algo
                break
            except Exception as exc:
                last_err = exc
                continue
        if algo is None:
            raise RuntimeError(
                f"Could not import official compaction class from {official_repo_path}. "
                f"Verify clone of https://github.com/adamzweiger/compaction. Last error: {last_err}"
            )

    Q_in = Q_ref.to(device=K_h.device, dtype=K_h.dtype)
    if hasattr(algo, "compute_compacted_cache"):
        res = algo.compute_compacted_cache(K_h, V_h, Q_in, t=int(m_keep))
    elif hasattr(algo, "compact_head"):
        res = algo.compact_head(K_h, V_h, Q_in, target_size=int(m_keep))
    else:
        raise RuntimeError(
            f"Official compaction object {type(algo).__name__} exposes neither "
            f"`compute_compacted_cache` nor `compact_head`."
        )

    if isinstance(res, tuple) and len(res) >= 3:
        C_k, beta, C_v = res[0], res[1], res[2]
        return C_k.to(K_h.device), C_v.to(V_h.device), beta.to(device=K_h.device, dtype=torch.float32)
    raise RuntimeError(f"Unexpected return value from official compaction API: {type(res)}")


@torch.no_grad()
def eval_attention_matching_from_base_state(
    model: torch.nn.Module,
    tokenizer: Any,
    base_state: dict[str, Any],
    suffix_ids: torch.Tensor,
    expected_answer: str,
    *,
    target_byte_ratio: float,
    mode: str = "local_faithful",
    official_repo_path: Optional[Path] = None,
    ref_tf_logprobs: torch.Tensor,
    ref_tf_greedy: torch.Tensor,
    max_new_tokens: int = 24,
    expected_answers: Optional[list[str]] = None,
    benchmark_name: str = "",
    seed: int = 20261214,
) -> dict[str, Any]:
    """Compact `[0, T_hist)` via Attention Matching directly from shared base prefill (zero redundant prefill!)."""
    device = base_state["device"]
    n_layers = base_state["n_layers"]
    n_kv_heads = base_state["n_kv_heads"]
    head_dim = base_state["head_dim"]
    gqa = base_state["gqa_group"]
    scaling = 1.0 / math.sqrt(head_dim)
    seq_len = base_state["seq_len"]
    obs_len = base_state["obs_len"]
    T_hist = base_state["T_hist"]
    full_ref_bytes = base_state["full_bf16_ref_bytes"]
    prefill_ms = base_state["prefill_ms"]
    last_logits = base_state["last_logits"]

    # Exact matched physical byte count (4*d BF16 KV + 4 B fp32 log-weight beta per compacted slot)
    tail_bytes = int(n_layers * n_kv_heads * obs_len * 4 * head_dim)
    avail_hist_bytes = max(0, int(math.floor(target_byte_ratio * full_ref_bytes)) - tail_bytes)
    slot_bytes = 4 * head_dim + 4
    m_keep = max(4, min(T_hist, avail_hist_bytes // max(n_layers * n_kv_heads * slot_bytes, 1)))

    _sync(device)
    t_comp0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    log_betas: dict[int, torch.Tensor] = {}
    comp_k_layers: list[torch.Tensor] = []
    comp_v_layers: list[torch.Tensor] = []

    for l_idx in range(n_layers):
        kl_src, vl_src = base_state["kv_layers"][l_idx]
        kl = kl_src.to(device) if kl_src.device != device else kl_src
        vl = vl_src.to(device) if vl_src.device != device else vl_src
        dtype_kv = kl.dtype
        kh_list, vh_list, lb_list = [], [], []
        q_src_layer = base_state.get("q_ctx_by_layer", {}).get(l_idx, base_state["q_obs_by_layer"][l_idx])
        for h in range(n_kv_heads):
            K_h = kl[0, h, :T_hist]
            V_h = vl[0, h, :T_hist]
            Q_c = q_src_layer[h * gqa : (h + 1) * gqa].reshape(-1, head_dim)
            if Q_c.shape[0] > 2048:
                q_idx = torch.linspace(0, Q_c.shape[0] - 1, steps=2048, device=Q_c.device).long()
                Q_c = Q_c[q_idx]
            if mode == "official" and official_repo_path is not None:
                Ck, Cv, bt = _try_official_compaction_head(official_repo_path, K_h, V_h, Q_c, m_keep)
                Ck_t, Cv_t, bt_t = Ck.to(dtype=dtype_kv), Cv.to(dtype=dtype_kv), bt.to(dtype=torch.float32)
            else:
                Ck_np, Cv_np, bt_np, _ = fit_attention_matching_faithful(
                    K_h.to(torch.float32).cpu().numpy(),
                    V_h.to(torch.float32).cpu().numpy(),
                    Q_c.to(torch.float32).cpu().numpy(),
                    m_keep,
                    scaling,
                    rng,
                )
                Ck_t = torch.from_numpy(Ck_np).to(device=device, dtype=dtype_kv)
                Cv_t = torch.from_numpy(Cv_np).to(device=device, dtype=dtype_kv)
                bt_t = torch.from_numpy(bt_np).to(device=device, dtype=torch.float32)
            kh_list.append(torch.cat([Ck_t, kl[0, h, T_hist:]], dim=0))
            vh_list.append(torch.cat([Cv_t, vl[0, h, T_hist:]], dim=0))
            lb_list.append(bt_t)
        comp_k_layers.append(torch.stack(kh_list, dim=0).unsqueeze(0).contiguous())
        comp_v_layers.append(torch.stack(vh_list, dim=0).unsqueeze(0).contiguous())
        log_betas[l_idx] = torch.stack(lb_list, dim=0).unsqueeze(0).contiguous()
        if base_state["offloaded_to_cpu"]:
            del kl, vl
    _sync(device)
    comp_ms = (time.perf_counter() - t_comp0) * 1000.0

    phys_bytes = int(n_layers * n_kv_heads * (m_keep * slot_bytes + obs_len * 4 * head_dim))

    def _build_fresh_cache() -> WeightedCompactedCache:
        c = WeightedCompactedCache(model.config, logical_seq_len=seq_len, log_betas=log_betas)
        for l_idx in range(n_layers):
            if hasattr(c, "layers"):
                # Populate internal layer cache directly without incrementing logical_seq_len
                super(WeightedCompactedCache, c).update(comp_k_layers[l_idx].clone(), comp_v_layers[l_idx].clone(), l_idx)
            else:
                c.key_cache.append(comp_k_layers[l_idx].clone())
                c.value_cache.append(comp_v_layers[l_idx].clone())
        return c

    # 1. Teacher-forced evaluation on held-out suffix_ids
    S = int(suffix_ids.shape[1])
    pos_tf = torch.arange(seq_len, seq_len + S, device=device).unsqueeze(0)
    c_tf = _build_fresh_cache()
    with use_weighted_compacted_attention(model, c_tf):
        tf_logits = model(input_ids=suffix_ids, position_ids=pos_tf, past_key_values=c_tf, use_cache=True).logits.float()

    pred_logits = torch.cat([last_logits.float().unsqueeze(1), tf_logits[:, :-1, :]], dim=1)[0]
    log_probs = F.log_softmax(pred_logits, dim=-1)
    nll = float(F.nll_loss(log_probs, suffix_ids[0]).item())
    ppl = float(math.exp(min(nll, 20.0)))
    greedy = pred_logits.argmax(dim=-1)
    kl_per_tok = (ref_tf_logprobs.exp() * (ref_tf_logprobs - log_probs)).sum(dim=-1)
    kl_48 = float(kl_per_tok.mean().item())
    kl_47 = float(kl_per_tok[1:].mean().item()) if kl_per_tok.numel() > 1 else kl_48
    tf_agree = float((greedy == ref_tf_greedy).float().mean().item())

    # 2. Free-running generation on fresh restored cache
    c_fr = _build_fresh_cache()
    with use_weighted_compacted_attention(model, c_fr):
        q_out = model(input_ids=suffix_ids, position_ids=pos_tf, past_key_values=c_fr, use_cache=True)
    cur_tok = q_out.logits[:, -1:, :].argmax(dim=-1)
    gen_ids = [int(cur_tok.item())]
    eos_id = getattr(tokenizer, "eos_token_id", None)
    for _ in range(max_new_tokens - 1):
        if eos_id is not None and gen_ids[-1] == eos_id:
            break
        cur_pos = torch.tensor([[c_fr.get_seq_length(0)]], dtype=torch.long, device=device)
        with use_weighted_compacted_attention(model, c_fr):
            step_out = model(input_ids=cur_tok, position_ids=cur_pos, past_key_values=c_fr, use_cache=True)
        cur_tok = step_out.logits[:, -1:, :].argmax(dim=-1)
        gen_ids.append(int(cur_tok.item()))

    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    scores = score_task_response(gen_text, expected_answer)
    ans_all = expected_answers if expected_answers else [expected_answer]
    lb_off = score_longbench_official(gen_text, ans_all, benchmark_name) if benchmark_name.startswith("longbench") else None

    return {
        "policy": f"attention_matching_{mode}",
        "m_keep": m_keep,
        "physical_persistent_bytes": phys_bytes,
        "full_bf16_ref_bytes": full_ref_bytes,
        "exact_byte_ratio": round(phys_bytes / max(full_ref_bytes, 1), 6),
        "prefill_ms": round(prefill_ms, 2),
        "total_compression_ms": round(comp_ms, 2),
        "perplexity": round(ppl, 4),
        "next_token_kl": round(kl_48, 6),
        "next_token_kl_47": round(kl_47, 6),
        "tf_greedy_agree": round(tf_agree, 4),
        "em": scores["em"],
        "f1": scores["f1"],
        "official_longbench_score": lb_off,
        "generated_text": gen_text,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Matched-Byte Live Comparison: Online AOD vs. Attention Matching")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--target-byte-ratio", type=float, default=0.25)
    parser.add_argument("--n-prompts", type=int, default=4)
    parser.add_argument("--benchmark-source", type=str, default="ruler", choices=["ruler", "longbench", "hybrid"])
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--official-longbench-gen-len", action="store_true")
    parser.add_argument("--longbench-zip", type=str, default=None)
    parser.add_argument("--official-compaction-repo", type=str, default=None,
                        help="Path to local clone of https://github.com/adamzweiger/compaction")
    parser.add_argument("--skip-local-am", action="store_true",
                        help="Skip slow CPU scipy local AM when --official-compaction-repo is provided.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device)
    dtype = _get_dtype(args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()

    cal_tasks = build_ruler_benchmark_suite(split="calibration", n_prompts=1, target_tokens=args.max_length, seed=args.seed)
    cal_fmt = format_verified_eval_prompt(tokenizer, cal_tasks[0], args.max_length)
    depth_weights = measure_calibration_depth_weights(model, cal_fmt["input_ids"].to(device))

    test_tasks = load_longbench_or_ruler_suite(
        source=args.benchmark_source, split="test",
        n_prompts=args.n_prompts, target_tokens=args.max_length, seed=args.seed,
        longbench_zip=args.longbench_zip,
    )

    official_repo = Path(args.official_compaction_repo) if args.official_compaction_repo else None
    per_prompt = []
    for ti, task in enumerate(test_tasks):
        fmt = format_verified_eval_prompt(tokenizer, task, args.max_length)
        full_ids = fmt["input_ids"].to(device)
        s_len = min(48, max(16, full_ids.shape[1] // 10))
        prefix_ids, suffix_ids = full_ids[:, :-s_len], full_ids[:, -s_len:]
        gen_limit = (
            official_longbench_max_new_tokens(task["benchmark"], args.max_new_tokens)
            if (args.official_longbench_gen_len and task["benchmark"].startswith("longbench"))
            else args.max_new_tokens
        )

        # Shared single prefill + single shared candidate profile across all policies!
        # Also capture strided causal context-prefill queries (zero future leakage) matching
        # `adamzweiger/compaction`'s ContextPrefillQueryGenerator so AM has an overdetermined bank.
        full_cache, base_state = capture_prefill_base_state(model, prefix_ids, capture_ctx_q_positions=512)
        full_mem = full_cache.measure_physical_memory_bytes()
        full_stats = {
            "prefill_ms": base_state["prefill_ms"],
            "profile_ms": 0.0,
            "pack_ms": 0.0,
            "total_compression_ms": 0.0,
            "full_bf16_ref_bytes": base_state["full_bf16_ref_bytes"],
            "physical_persistent_bytes": full_mem["persistent_allocated_bytes"],
            "physical_byte_ratio": 1.0,
            "dp_feasible": True,
            "dp_exact": True,
        }
        rec_full, ref_lp, ref_gr = eval_from_prepared_cache(
            model, tokenizer, full_cache, base_state["last_logits"], full_stats,
            suffix_ids, task["expected_answer"],
            policy_name="full_kv", max_new_tokens=gen_limit,
            expected_answers=task.get("answers"), benchmark_name=task["benchmark"],
        )
        assert ref_lp is not None and ref_gr is not None
        del full_cache
        if device.type == "cuda":
            torch.cuda.empty_cache()

        shared_prof = profile_all_heads_from_base_state(
            base_state, prot_strategy="cast_contribution_weighted", horizons=(256.0,),
            layer_sensitivity_weights=depth_weights,
        )
        c_oe, l_oe, st_oe = build_packed_cache_from_base_state(
            model.config, base_state, shared_profile=shared_prof,
            target_byte_ratio=args.target_byte_ratio, alloc_mode="online_vectorized",
            objective="current_output_error", layer_sensitivity_weights=depth_weights,
        )
        rec_oe, _, _ = eval_from_prepared_cache(
            model, tokenizer, c_oe, l_oe, st_oe, suffix_ids, task["expected_answer"],
            policy_name="online_outerr", ref_tf_logprobs=ref_lp, ref_tf_greedy=ref_gr,
            max_new_tokens=gen_limit, expected_answers=task.get("answers"), benchmark_name=task["benchmark"],
        )
        del c_oe

        c_aod, l_aod, st_aod = build_packed_cache_from_base_state(
            model.config, base_state, shared_profile=shared_prof,
            target_byte_ratio=args.target_byte_ratio, alloc_mode="online_vectorized",
            objective="finite_horizon_dH", horizon_H=256.0, layer_sensitivity_weights=depth_weights,
        )
        rec_aod, _, _ = eval_from_prepared_cache(
            model, tokenizer, c_aod, l_aod, st_aod, suffix_ids, task["expected_answer"],
            policy_name="online_aod", ref_tf_logprobs=ref_lp, ref_tf_greedy=ref_gr,
            max_new_tokens=gen_limit, expected_answers=task.get("answers"), benchmark_name=task["benchmark"],
        )
        del c_aod, shared_prof

        pol_map = {
            "full_kv": rec_full,
            "online_outerr": rec_oe,
            "online_aod": rec_aod,
        }
        if not (args.skip_local_am and official_repo is not None):
            pol_map["attention_matching_local"] = eval_attention_matching_from_base_state(
                model, tokenizer, base_state, suffix_ids, task["expected_answer"],
                target_byte_ratio=args.target_byte_ratio, mode="local_faithful",
                ref_tf_logprobs=ref_lp, ref_tf_greedy=ref_gr,
                max_new_tokens=gen_limit, expected_answers=task.get("answers"),
                benchmark_name=task["benchmark"], seed=args.seed + ti,
            )
        if official_repo is not None:
            pol_map["attention_matching_official"] = eval_attention_matching_from_base_state(
                model, tokenizer, base_state, suffix_ids, task["expected_answer"],
                target_byte_ratio=args.target_byte_ratio, mode="official",
                official_repo_path=official_repo,
                ref_tf_logprobs=ref_lp, ref_tf_greedy=ref_gr,
                max_new_tokens=gen_limit, expected_answers=task.get("answers"),
                benchmark_name=task["benchmark"], seed=args.seed + ti,
            )
        del base_state

        per_prompt.append({
            "doc_id": task["doc_id"],
            "benchmark": task["benchmark"],
            "seq_len": int(full_ids.shape[1]),
            "policies": pol_map,
        })
        if device.type == "cuda":
            torch.cuda.empty_cache()

    pol_names = list(per_prompt[0]["policies"].keys())
    summary = {}
    for pn in pol_names:
        recs = [p["policies"][pn] for p in per_prompt]
        summary[pn] = {
            "exact_byte_ratio_mean": round(float(np.mean([r["exact_byte_ratio"] for r in recs])), 5),
            "kl47_mean": round(float(np.mean([r["next_token_kl_47"] for r in recs])), 6),
            "kl47_median": round(float(np.median([r["next_token_kl_47"] for r in recs])), 6),
            "ppl_mean": round(float(np.mean([r["perplexity"] for r in recs])), 4),
            "em_mean": round(float(np.mean([r["em"] for r in recs])), 4),
            "comp_ms_mean": round(float(np.mean([r["total_compression_ms"] for r in recs])), 1),
        }

    def _kl47(pn: str) -> np.ndarray:
        return np.array([p["policies"][pn]["next_token_kl_47"] for p in per_prompt], dtype=np.float64)

    contrasts = {
        "aod_vs_outerr": paired_full_stats(_kl47("online_aod"), _kl47("online_outerr")),
    }
    if "attention_matching_local" in pol_names:
        contrasts["aod_vs_am_local"] = paired_full_stats(_kl47("online_aod"), _kl47("attention_matching_local"))
    if "attention_matching_official" in pol_names:
        contrasts["aod_vs_am_official"] = paired_full_stats(_kl47("online_aod"), _kl47("attention_matching_official"))

    out_obj = {
        "experiment": "Matched-Byte Live Comparison: Online AOD vs. Attention Matching",
        "model_id": args.model,
        "max_length": args.max_length,
        "target_byte_ratio": args.target_byte_ratio,
        "n_prompts": len(per_prompt),
        "official_compaction_repo": str(official_repo) if official_repo else None,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "contrasts_kl47": contrasts,
        "per_prompt": per_prompt,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"Saved Attention Matching comparison ({out_obj['elapsed_sec']}s) -> {out_p}")
    for pn, v in summary.items():
        print(f"  {pn:28s}: B={v['exact_byte_ratio_mean']:.5f} KL47={v['kl47_mean']:.6f} EM={v['em_mean']:.3f} comp={v['comp_ms_mean']:.1f}ms")


if __name__ == "__main__":
    main()
