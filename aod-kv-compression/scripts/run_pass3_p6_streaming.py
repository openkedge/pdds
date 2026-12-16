#!/usr/bin/env python3
"""Pass 3 (P6): Repeated Streaming Block-Sealing Lifecycle & Delayed Retrieval Gate (Gate C).

Implements the exact single-seal online streaming lifecycle:
  At each boundary b = 1..K:
    1. Prefill / append incoming exact KV chunk into the active tail.
    2. Evaluate uniform-length quantization candidates + P1 residual protection on the oldest unsealed block.
    3. Seal the block ONCE (never requantized!) and drop its BF16 copy from the exact tail.
    4. Update the maintained cumulative certificate (Theorem D4: max_b tau_b) & exact physical bytes.
    5. Continue streaming new chunks and decoding.

Compares on identical multi-boundary streams with planted delayed-retrieval needles in EVERY block:
  - `full_kv`: exact uncompressed BF16 reference
  - `one_shot_cast`: compress entire historical prefix in a single boundary
  - `streaming_single_seal_cast`: K repeated sealing boundaries (each block sealed ONCE!)
  - `streaming_single_seal_out_err`: K repeated sealing boundaries using current-output-error objective
  - `forbidden_requantize_control`: deliberately requantizes prior blocks at every boundary (verifying drift!)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cast3.benchmarks_p5 import _make_filler_paragraphs, score_task_response
from cast3.inference_integration import _apply_rope_pair, _last_logit_kwargs
from cast3.packed_cache import (
    PackedCASTQuantCache,
    build_packed_head_block,
    use_packed_cast_attention,
)
from cast3.pass3_allocator_and_baselines import (
    compress_prefill_into_packed_cache,
    profile_head_uniform_candidates_gpu,
    solve_isolated_allocation,
)


def _get_dtype(s: str) -> torch.dtype:
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[s]


def build_multiboundary_stream_doc(
    n_blocks: int,
    tokens_per_block: int,
    seed: int = 20261212,
) -> dict[str, Any]:
    """Build a multi-block streaming document planting one verifiable needle inside EACH block."""
    rng = np.random.default_rng(seed)
    block_texts = []
    needles = []
    for b in range(n_blocks):
        fillers = _make_filler_paragraphs(rng, max(128, tokens_per_block - 48), f"STRB{b}")
        key = f"STREAM_BLK{b}_CODE"
        val = f"{int(rng.integers(100000, 999999))}"
        needle = f"CHECKPOINT RECORD: The verified security code for {key} is {val}."
        ins = max(1, len(fillers) // 2)
        fillers.insert(ins, needle)
        block_texts.append("\n\n".join(fillers))
        needles.append({
            "block_idx": b,
            "key": key,
            "expected": val,
            "question": f"What is the verified security code for {key} from the checkpoints above? Reply with ONLY the 6-digit number.",
        })
    return {"block_texts": block_texts, "needles": needles}


@torch.no_grad()
def _query_needle_on_cache(
    model: torch.nn.Module,
    tokenizer: Any,
    cache: PackedCASTQuantCache,
    question: str,
    expected: str,
    *,
    max_new_tokens: int = 16,
) -> dict[str, Any]:
    """Snapshot unsealed tail, ask a delayed-retrieval question, score EM/F1, then restore tail!"""
    device = next(model.parameters()).device
    n_layers = int(model.config.num_hidden_layers)
    # Record exact pre-query tail lengths (0 extra VRAM vs. cloning 4 GiB full_kv at 32K!)
    saved_tail_lens = []
    for l_idx in range(n_layers):
        kt, _ = cache.get_tail_kv(l_idx)
        saved_tail_lens.append(int(kt.shape[-2]) if kt is not None else 0)
    saved_len = cache.logical_seq_len

    q_str = f"\n\nQuestion: {question}\nAnswer:"
    q_ids = tokenizer(q_str, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    pos_q = torch.arange(saved_len, saved_len + q_ids.shape[1], device=device).unsqueeze(0)
    with use_packed_cast_attention(model, cache):
        out = model(input_ids=q_ids, position_ids=pos_q, past_key_values=cache, use_cache=True)
    cur_tok = out.logits[:, -1:, :].argmax(dim=-1)
    gen_ids = [int(cur_tok.item())]
    eos_id = getattr(tokenizer, "eos_token_id", None)
    for _ in range(max_new_tokens - 1):
        if eos_id is not None and gen_ids[-1] == eos_id:
            break
        pos_s = torch.tensor([[cache.get_seq_length(0)]], dtype=torch.long, device=device)
        with use_packed_cast_attention(model, cache):
            st = model(input_ids=cur_tok, position_ids=pos_s, past_key_values=cache, use_cache=True)
        cur_tok = st.logits[:, -1:, :].argmax(dim=-1)
        gen_ids.append(int(cur_tok.item()))

    # Truncate tail layer-by-layer back to exact pre-query length (peak extra VRAM = 1 layer!)
    for l_idx in range(n_layers):
        tlen = saved_tail_lens[l_idx]
        kt_cur, vt_cur = cache.get_tail_kv(l_idx)
        if kt_cur is not None and vt_cur is not None and int(kt_cur.shape[-2]) != tlen:
            cache.set_tail_kv(l_idx, kt_cur[:, :, :tlen].clone(), vt_cur[:, :, :tlen].clone())
    cache.logical_seq_len = saved_len

    gen_txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
    sc = score_task_response(gen_txt, expected)
    sc["generated_preview"] = gen_txt[:80]
    return sc


@torch.no_grad()
def run_streaming_lifecycle(
    model: torch.nn.Module,
    tokenizer: Any,
    chunk_id_list: list[torch.Tensor],
    needles: list[dict[str, Any]],
    *,
    mode: str,
    target_byte_ratio: float = 0.25,
    obs_window: int = 48,
    group_size: int = 32,
) -> dict[str, Any]:
    """Execute one streaming policy across `len(chunk_id_list)` boundaries."""
    device = chunk_id_list[0].device
    n_layers = int(model.config.num_hidden_layers)
    n_q_heads = int(model.config.num_attention_heads)
    n_kv_heads = int(getattr(model.config, "num_key_value_heads", n_q_heads))
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // n_q_heads))
    gqa = n_q_heads // n_kv_heads
    scaling = 1.0 / math.sqrt(head_dim)

    all_ids = torch.cat(chunk_id_list, dim=1)
    total_len = int(all_ids.shape[1])
    full_bf16_ref = int(n_layers * n_kv_heads * total_len * head_dim * 4)

    if mode in ("full_kv", "one_shot_cast"):
        t0 = time.perf_counter()
        cache, last_logits, st = compress_prefill_into_packed_cache(
            model, all_ids,
            target_byte_ratio=target_byte_ratio,
            objective="finite_horizon_dH", horizon_H=256.0,
            alloc_mode="full_kv" if mode == "full_kv" else "online_vectorized",
            obs_window=obs_window, group_size=group_size,
        )
        maint_ms = st["total_compression_ms"]
        boundary_logs = [{
            "boundary": 1 if mode == "one_shot_cast" else 0,
            "sealed_len": cache.sealed_len.get(0, 0),
            "persistent_byte_ratio": st["physical_byte_ratio"],
            "cumulative_max_tau_cert": cache.measure_physical_memory_bytes()["max_sealed_block_tau_cert"],
            "maintenance_ms": maint_ms,
        }]
    else:
        # True repeated online block-sealing lifecycle!
        cache = PackedCASTQuantCache(config=model.config)
        boundary_logs = []
        total_maint_ms = 0.0
        objective = "current_output_error" if mode == "streaming_single_seal_out_err" else "finite_horizon_dH"
        requant_control = (mode == "forbidden_requantize_control")
        matched_requant_control = (mode == "matched_byte_requant_control")

        for b_idx, ch_ids in enumerate(chunk_id_list):
            ch_len = int(ch_ids.shape[1])
            start_pos = cache.get_seq_length(0)
            pos_ids = torch.arange(start_pos, start_pos + ch_len, device=device).unsqueeze(0)

            # Hook post-RoPE observation queries from final `obs_use` tokens of this chunk
            obs_use = min(obs_window, max(8, ch_len // 4))
            q_obs: dict[int, torch.Tensor] = {}
            hooks = []
            for l_idx in range(n_layers):
                attn = model.model.layers[l_idx].self_attn
                st_h: dict[str, Any] = {}

                def make_pre(st_d):
                    def pre(_m, args, kwargs):
                        pe = kwargs.get("position_embeddings", None)
                        if pe is None and len(args) >= 2:
                            pe = args[1]
                        if pe is not None:
                            st_d["cos"], st_d["sin"] = pe[0][:, -obs_use:], pe[1][:, -obs_use:]
                    return pre

                def make_q(idx, st_d):
                    def qh(_m, _i, out):
                        qs = out[:, -obs_use:, :].view(1, obs_use, n_q_heads, head_dim).transpose(1, 2)
                        qr, _ = _apply_rope_pair(qs, qs[:, :1], st_d["cos"], st_d["sin"])
                        q_obs[idx] = qr[0].detach()
                    return qh

                hooks.append(attn.register_forward_pre_hook(make_pre(st_h), with_kwargs=True))
                hooks.append(attn.q_proj.register_forward_hook(make_q(l_idx, st_h)))

            with use_packed_cast_attention(model, cache):
                out = model(
                    input_ids=ch_ids, position_ids=pos_ids,
                    past_key_values=cache, use_cache=True,
                    **_last_logit_kwargs(model),
                )
            for hk in hooks:
                hk.remove()
            last_logits = out.logits[:, -1, :].detach()

            # Boundary compression: seal oldest `(tail_len - obs_use)` tokens ONCE!
            kt0, _ = cache.get_tail_kv(0)
            assert kt0 is not None
            tail_len = int(kt0.shape[-2])
            seal_len = tail_len - obs_use
            if seal_len < 32:
                continue

            t_m0 = time.perf_counter()
            if (requant_control or matched_requant_control) and cache.sealed_len.get(0, 0) > 0:
                # Re-compression control: unpack all earlier sealed blocks & re-quantize!
                if matched_requant_control:
                    # Matched-byte recompression control: re-run exact DP at identical target_byte_ratio on decoded history
                    all_kv_by_l: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
                    head_profiles = []
                    head_coords = []
                    offload_req = bool(device.type == "cuda" and (cache.sealed_len.get(0, 0) + seal_len) > 8192)
                    for l_idx in range(n_layers):
                        ks, vs = cache.reconstruct_sealed_layer(l_idx, out_dtype=kt0.dtype)
                        kt, vt = cache.get_tail_kv(l_idx)
                        assert kt is not None and vt is not None
                        k_all_l = torch.cat([ks, kt[:, :, :seal_len]], dim=-2)
                        v_all_l = torch.cat([vs, vt[:, :, :seal_len]], dim=-2)
                        for h in range(n_kv_heads):
                            Q_c = q_obs[l_idx][h * gqa : (h + 1) * gqa].reshape(-1, head_dim)
                            hp = profile_head_uniform_candidates_gpu(
                                k_all_l[0, h], v_all_l[0, h], Q_c, scaling,
                                group_size=group_size, horizons=(256.0,),
                            )
                            head_profiles.append(hp)
                            head_coords.append((l_idx, h))
                        if offload_req:
                            all_kv_by_l.append((k_all_l.to("cpu"), v_all_l.to("cpu"), kt, vt))
                            del ks, vs, k_all_l, v_all_l
                        else:
                            all_kv_by_l.append((k_all_l, v_all_l, kt, vt))
                    sol = solve_isolated_allocation(head_profiles, target_byte_ratio, objective=objective, horizon_key="256", solver="exact_dp")
                    by_l: dict[int, list[tuple[int, dict[str, Any]]]] = {l: [] for l in range(n_layers)}
                    for (l_idx, h), ch in zip(head_coords, sol["choices"]):
                        by_l[l_idx].append((h, ch))
                    for l_idx in range(n_layers):
                        k_all_src, v_all_src, kt, vt = all_kv_by_l[l_idx]
                        k_all_l = k_all_src.to(device) if k_all_src.device != device else k_all_src
                        v_all_l = v_all_src.to(device) if v_all_src.device != device else v_all_src
                        cache.sealed_blocks[l_idx] = [[] for _ in range(n_kv_heads)]
                        cache.sealed_len[l_idx] = 0
                        ov_dt = kt.dtype if kt.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
                        blks = [
                            build_packed_head_block(
                                k_all_l[0, h], v_all_l[0, h],
                                rep_name=ch["rep_name"], bits_k=ch["bits_k"], bits_v=ch["bits_v"],
                                group_size=group_size, prot_idx=ch["prot_idx"],
                                log_c=ch["log_c"], tau_cert_upper=ch["cal_cert_d3a"],
                                overlay_dtype=ov_dt,
                            )
                            for h, ch in sorted(by_l[l_idx])
                        ]
                        cache.seal_layer_block(l_idx, blks, kt[:, :, seal_len:].clone(), vt[:, :, seal_len:].clone())
                        if offload_req:
                            del k_all_l, v_all_l
                else:
                    for l_idx in range(n_layers):
                        ks, vs = cache.reconstruct_sealed_layer(l_idx, out_dtype=kt0.dtype)
                        kt, vt = cache.get_tail_kv(l_idx)
                        assert kt is not None and vt is not None
                        k_all_l = torch.cat([ks, kt[:, :, :seal_len]], dim=-2)
                        v_all_l = torch.cat([vs, vt[:, :, :seal_len]], dim=-2)
                        cache.sealed_blocks[l_idx] = [[] for _ in range(n_kv_heads)]
                        cache.sealed_len[l_idx] = 0
                        blks = [
                            build_packed_head_block(
                                k_all_l[0, h], v_all_l[0, h],
                                rep_name="quant_2bit_requant", bits_k=2, bits_v=2, group_size=group_size,
                                overlay_dtype=kt.dtype if kt.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16,
                            )
                            for h in range(n_kv_heads)
                        ]
                        cache.seal_layer_block(l_idx, blks, kt[:, :, seal_len:].clone(), vt[:, :, seal_len:].clone())
            else:
                # LEGAL SINGLE-SEAL LIFECYCLE: profile & seal ONLY the new `seal_len` block!
                head_profiles = []
                head_coords = []
                for l_idx in range(n_layers):
                    kt, vt = cache.get_tail_kv(l_idx)
                    assert kt is not None and vt is not None
                    for h in range(n_kv_heads):
                        Q_c = q_obs[l_idx][h * gqa : (h + 1) * gqa].reshape(-1, head_dim)
                        hp = profile_head_uniform_candidates_gpu(
                            kt[0, h, :seal_len], vt[0, h, :seal_len], Q_c, scaling,
                            group_size=group_size, horizons=(256.0,),
                        )
                        head_profiles.append(hp)
                        head_coords.append((l_idx, h))
                sol = solve_isolated_allocation(head_profiles, target_byte_ratio, objective=objective, horizon_key="256", solver="exact_dp")
                by_l: dict[int, list[tuple[int, dict[str, Any]]]] = {l: [] for l in range(n_layers)}
                for (l_idx, h), ch in zip(head_coords, sol["choices"]):
                    by_l[l_idx].append((h, ch))
                for l_idx in range(n_layers):
                    kt, vt = cache.get_tail_kv(l_idx)
                    assert kt is not None and vt is not None
                    ov_dt = kt.dtype if kt.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
                    blks = []
                    for h, ch in sorted(by_l[l_idx]):
                        blks.append(
                            build_packed_head_block(
                                kt[0, h, :seal_len], vt[0, h, :seal_len],
                                rep_name=ch["rep_name"], bits_k=ch["bits_k"], bits_v=ch["bits_v"],
                                group_size=group_size, prot_idx=ch["prot_idx"],
                                log_c=ch["log_c"], tau_cert_upper=ch["cal_cert_d3a"],
                                overlay_dtype=ov_dt,
                            )
                        )
                    cache.seal_layer_block(l_idx, blks, kt[:, :, seal_len:].clone(), vt[:, :, seal_len:].clone())

            if device.type == "cuda":
                torch.cuda.synchronize()
            elif device.type == "mps":
                torch.mps.synchronize()
            b_ms = (time.perf_counter() - t_m0) * 1000.0
            total_maint_ms += b_ms
            mem_b = cache.measure_physical_memory_bytes()
            cur_ref = int(n_layers * n_kv_heads * cache.get_seq_length(0) * head_dim * 4)
            boundary_logs.append({
                "boundary": b_idx + 1,
                "sealed_len": cache.sealed_len.get(0, 0),
                "total_logical_len": cache.get_seq_length(0),
                "persistent_byte_ratio": round(mem_b["persistent_allocated_bytes"] / max(cur_ref, 1), 4),
                "cumulative_max_tau_cert": mem_b["max_sealed_block_tau_cert"],
                "maintenance_ms": round(b_ms, 2),
            })
        maint_ms = round(total_maint_ms, 2)

    # Evaluate delayed retrieval across ALL planted needles (early, middle, late blocks!)
    needle_results = []
    for nd in needles:
        sc = _query_needle_on_cache(model, tokenizer, cache, nd["question"], nd["expected"])
        needle_results.append({
            "block_idx": nd["block_idx"],
            "expected": nd["expected"],
            **sc,
        })

    mem_end = cache.measure_physical_memory_bytes()
    return {
        "mode": mode,
        "final_logical_len": cache.get_seq_length(0),
        "sealed_blocks_per_head": mem_end["sealed_blocks_per_head"],
        "final_physical_byte_ratio": round(mem_end["persistent_allocated_bytes"] / max(full_bf16_ref, 1), 4),
        "cumulative_max_tau_cert": mem_end["max_sealed_block_tau_cert"],
        "total_maintenance_ms": maint_ms,
        "delayed_retrieval_em_mean": round(float(np.mean([r["em"] for r in needle_results])), 4),
        "delayed_retrieval_f1_mean": round(float(np.mean([r["f1"] for r in needle_results])), 4),
        "per_block_needles": needle_results,
        "boundary_trajectory": boundary_logs,
        "final_last_logits_norm": round(float(last_logits.float().norm().item()), 4),
        "_last_logits": last_logits.float().cpu(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pass 3 P6 Repeated Streaming Block-Sealing Experiment")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--n-blocks", type=int, default=4)
    parser.add_argument("--tokens-per-block", type=int, default=256)
    parser.add_argument("--target-byte-ratio", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--include-matched-byte-requant", action="store_true",
                        help="Also run matched-byte (25% B) repeated-recompression control.")
    parser.add_argument("--modes", type=str, default=None,
                        help="Optional comma-separated subset of streaming modes to run (must start with full_kv).")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=_get_dtype(args.dtype)).to(device).eval()

    stream = build_multiboundary_stream_doc(args.n_blocks, args.tokens_per_block, seed=args.seed)
    chunk_ids = [
        tokenizer(txt, return_tensors="pt", add_special_tokens=(i == 0)).input_ids[:, : args.tokens_per_block].to(device)
        for i, txt in enumerate(stream["block_texts"])
    ]

    if args.modes:
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        if "full_kv" not in modes:
            modes = ["full_kv"] + modes
    else:
        modes = [
            "full_kv",
            "one_shot_cast",
            "streaming_single_seal_cast",
            "streaming_single_seal_out_err",
            "forbidden_requantize_control",
        ]
        if args.include_matched_byte_requant:
            modes.append("matched_byte_requant_control")
    results: dict[str, Any] = {}
    ref_lp = None
    for m in modes:
        res = run_streaming_lifecycle(
            model, tokenizer, chunk_ids, stream["needles"],
            mode=m, target_byte_ratio=args.target_byte_ratio,
        )
        logits_m = res.pop("_last_logits")
        lp_m = F.log_softmax(logits_m, dim=-1)
        if m == "full_kv":
            ref_lp = lp_m
            res["final_step_kl_vs_full"] = 0.0
        else:
            assert ref_lp is not None
            kl = float((ref_lp.exp() * (ref_lp - lp_m)).sum().item())
            res["final_step_kl_vs_full"] = round(kl, 6)
        results[m] = res
        print(f"  [{m:30s}] blocks={res['sealed_blocks_per_head']} B={res['final_physical_byte_ratio']:.3f} "
              f"KL={res['final_step_kl_vs_full']:.5f} EM={res['delayed_retrieval_em_mean']:.2f} "
              f"tau_cert={res['cumulative_max_tau_cert']:.3f} maint={res['total_maintenance_ms']:.0f}ms")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_obj = {
        "model_id": args.model,
        "n_blocks": args.n_blocks,
        "tokens_per_block": args.tokens_per_block,
        "total_stream_tokens": sum(int(c.shape[1]) for c in chunk_ids),
        "target_byte_ratio": args.target_byte_ratio,
        "device": args.device,
        "dtype": args.dtype,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "policies": results,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, indent=2))
    print(f"Saved P6 Streaming results ({out_obj['elapsed_sec']}s) -> {out_p}")


if __name__ == "__main__":
    main()
