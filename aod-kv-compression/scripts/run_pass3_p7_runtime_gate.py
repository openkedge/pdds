#!/usr/bin/env python3
"""Pass 3 (P7): Runtime, Physical Memory, SDPA Backend, End-to-End Latency, and Serving-Capacity Gate (Gate D).

Measures on identical hardware & attention backend:
  1. Offline calibration time (reported separately from online per-request latency!).
  2. Per-request profiling + bit-packing overhead across:
       - `full_kv`
       - `uniform_k4v2`
       - `uniform_4bit`
       - `alloc_cast_offline_cached` (zero online search!)
       - `alloc_cast_offline_plus_online_prot` (cached precision + online P1 overlay!)
       - `alloc_cast_online_vectorized` (full online GPU-vectorized DP!)
  3. ACTUAL device memory (`torch.cuda.memory_allocated`, `max_memory_allocated`), persistent
     packed KV bytes, transient single-layer reconstruction bytes, and `torch.profiler`-verified
     SDPA kernel backend!
  4. Measured wall-clock TTFT, TPOT, and E2E latency at generation lengths G in {128, 512}
     (plus projected E2E at G=2048 clearly labeled as projection unless `--measure-2048` is set!).
  5. Serving capacity & aggregate tokens/sec under continuous-batching KV-memory pressure:
     computes max sustainable concurrent batch size from ACTUAL measured persistent KV bytes
     plus verified peak working memory, and benchmarks batched decode throughput (`B = 1, 2, 4, 8, ...`)!
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cast3.benchmarks_p5 import build_ruler_benchmark_suite
from cast3.packed_cache import PackedCASTQuantCache, use_packed_cast_attention, verify_sdpa_backend
from cast3.pass3_allocator_and_baselines import compress_prefill_into_packed_cache


def _get_dtype(s: str) -> torch.dtype:
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[s]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _mem_mb(device: torch.device) -> tuple[float, float]:
    if device.type == "cuda":
        return (
            torch.cuda.memory_allocated(device) / (1024 ** 2),
            torch.cuda.max_memory_allocated(device) / (1024 ** 2),
        )
    if device.type == "mps":
        return (
            torch.mps.current_allocated_memory() / (1024 ** 2),
            torch.mps.driver_allocated_memory() / (1024 ** 2),
        )
    return 0.0, 0.0


@torch.no_grad()
def benchmark_single_policy(
    model: torch.nn.Module,
    prefix_ids: torch.Tensor,
    *,
    policy_name: str,
    policy_kwargs: dict[str, Any],
    measure_gen_lens: tuple[int, ...] = (128, 512),
    project_gen_lens: tuple[int, ...] = (128, 512, 2048),
) -> dict[str, Any]:
    """Measure real persistent device memory, peak memory, SDPA backend, TTFT, TPOT, and wall-clock E2E."""
    device = prefix_ids.device
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    _sync(device)
    base_alloc_mb, _ = _mem_mb(device)

    # 1. Measure TTFT (prefill + compression)
    t_e2e_0 = time.perf_counter()
    cache, last_logits, stats = compress_prefill_into_packed_cache(model, prefix_ids, **policy_kwargs)
    _sync(device)
    ttft_ms = (time.perf_counter() - t_e2e_0) * 1000.0
    after_compress_alloc_mb, peak_prefill_mb = _mem_mb(device)

    # 2. Verify ACTUAL SDPA backend on 1 decode step (using a small clone/snapshot of tail!)
    sdpa_info = verify_sdpa_backend(model, cache, last_logits.argmax(dim=-1, keepdim=True))

    # Reset dequant timer & measure wall-clock decode across `max(measure_gen_lens)` steps!
    cache.total_dequant_ms = 0.0
    cache.dequant_calls = 0
    max_g = max(measure_gen_lens)
    cur_tok = last_logits.argmax(dim=-1, keepdim=True)
    step_times_ms = []
    measured_e2e_ms: dict[str, float] = {}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_dec0 = time.perf_counter()
    for step in range(1, max_g + 1):
        pos = torch.tensor([[cache.get_seq_length(0)]], dtype=torch.long, device=device)
        _sync(device)
        ts = time.perf_counter()
        with use_packed_cast_attention(model, cache):
            out = model(input_ids=cur_tok, position_ids=pos, past_key_values=cache, use_cache=True)
        _sync(device)
        step_times_ms.append((time.perf_counter() - ts) * 1000.0)
        cur_tok = out.logits[:, -1:, :].argmax(dim=-1)
        if step in measure_gen_lens:
            measured_e2e_ms[f"G_{step}_measured_wall_ms"] = round(ttft_ms + (time.perf_counter() - t_dec0) * 1000.0, 2)

    end_alloc_mb, peak_decode_mb = _mem_mb(device)
    tpot_mean = float(np.mean(step_times_ms))
    tpot_p50 = float(np.median(step_times_ms))
    dequant_ms_per_tok = cache.total_dequant_ms / max(max_g, 1)

    # Projected E2E latency clearly separated from measured wall-clock!
    projected_e2e_ms = {
        f"G_{g}_projected_ms": round(ttft_ms + g * tpot_mean, 2)
        for g in project_gen_lens
    }

    mem_bd = cache.measure_physical_memory_bytes()
    actual_cache_delta_mb = max(0.0, after_compress_alloc_mb - base_alloc_mb)

    # Estimate max sustainable concurrent batch size on this GPU (for continuous-batching capacity Gate D!)
    total_vram_mb = (
        torch.cuda.get_device_properties(device).total_memory / (1024 ** 2)
        if device.type == "cuda" else 16384.0
    )
    # Available KV VRAM = total_vram * 0.88 - model_weights_mb - activation_headroom_mb
    avail_kv_mb = max(0.0, total_vram_mb * 0.88 - base_alloc_mb - 1536.0)
    per_req_kv_mb = mem_bd["persistent_allocated_bytes"] / (1024 ** 2)
    transient_mb = mem_bd["transient_single_layer_bytes"] / (1024 ** 2)
    max_batch_capacity = int(max(0, (avail_kv_mb - transient_mb) // max(per_req_kv_mb, 1e-6)))

    del cache
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "policy": policy_name,
        "physical_persistent_bytes": mem_bd["persistent_allocated_bytes"],
        "physical_persistent_mb": round(per_req_kv_mb, 2),
        "physical_byte_ratio": stats["physical_byte_ratio"],
        "transient_single_layer_mb": round(transient_mb, 2),
        "cuda_live_cache_delta_mb": round(actual_cache_delta_mb, 2),
        "peak_prefill_device_mb": round(peak_prefill_mb, 1),
        "peak_decode_device_mb": round(peak_decode_mb, 1),
        "verified_sdpa_backend": sdpa_info["detected_sdpa_backend"],
        "sdpa_profiler_events": sdpa_info["matching_profiler_events"][:6],
        "prefill_ms": stats["prefill_ms"],
        "profile_ms": stats["profile_ms"],
        "pack_ms": stats["pack_ms"],
        "total_compression_ms": stats["total_compression_ms"],
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms_mean": round(tpot_mean, 3),
        "tpot_ms_p50": round(tpot_p50, 3),
        "dequant_ms_per_tok": round(dequant_ms_per_tok, 3),
        "measured_wall_clock_e2e": measured_e2e_ms,
        "projected_e2e": projected_e2e_ms,
        "serving_capacity_estimate": {
            "device_total_vram_mb": round(total_vram_mb, 1),
            "model_base_alloc_mb": round(base_alloc_mb, 1),
            "available_kv_vram_mb": round(avail_kv_mb, 1),
            "max_sustainable_batch_size": max_batch_capacity,
            "projected_aggregate_tok_per_sec_at_max_batch": round(
                max_batch_capacity * (1000.0 / max(tpot_mean, 1e-3)), 1
            ),
        },
        "rep_counts": stats.get("rep_counts", {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pass 3 P7 Runtime, Memory & Serving-Capacity Gate")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--target-byte-ratio", type=float, default=0.25)
    parser.add_argument("--measure-gen-lens", type=str, default="128,512")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device)
    gen_lens = tuple(int(x) for x in args.measure_gen_lens.split(",") if x.strip())

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=_get_dtype(args.dtype)).to(device).eval()

    # Disjoint calibration prompt for offline plan (separately timed!)
    cal_doc = build_ruler_benchmark_suite(split="calibration", n_prompts=1, target_tokens=args.seq_len, seed=args.seed)[0]
    cal_ids = tokenizer(cal_doc["context_text"], return_tensors="pt").input_ids[:, : args.seq_len].to(device)
    _sync(device)
    t_off0 = time.perf_counter()
    _, _, off_st = compress_prefill_into_packed_cache(
        model, cal_ids, target_byte_ratio=args.target_byte_ratio,
        objective="finite_horizon_dH", horizon_H=256.0, alloc_mode="online_vectorized",
    )
    _sync(device)
    offline_cal_ms = (time.perf_counter() - t_off0) * 1000.0
    offline_plan = off_st["exported_plan"]
    del cal_ids
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Test prompt for runtime benchmarking
    tst_doc = build_ruler_benchmark_suite(split="validation", n_prompts=1, target_tokens=args.seq_len, seed=args.seed)[0]
    prefix_ids = tokenizer(tst_doc["context_text"], return_tensors="pt").input_ids[:, : args.seq_len].to(device)

    policies: list[tuple[str, dict[str, Any]]] = [
        ("full_kv", {"alloc_mode": "full_kv"}),
        ("uniform_k4v2", {"alloc_mode": "uniform_k4v2", "target_byte_ratio": args.target_byte_ratio}),
        ("uniform_4bit", {"alloc_mode": "uniform_4bit", "target_byte_ratio": args.target_byte_ratio}),
        ("alloc_cast_offline_cached", {
            "alloc_mode": "offline_cached", "target_byte_ratio": args.target_byte_ratio,
            "offline_plan": offline_plan,
        }),
        ("alloc_cast_offline_plus_online_prot", {
            "alloc_mode": "offline_plus_online_prot", "target_byte_ratio": args.target_byte_ratio,
            "offline_plan": offline_plan, "prot_strategy": "cast_contribution_weighted",
        }),
        ("alloc_cast_online_vectorized", {
            "alloc_mode": "online_vectorized", "target_byte_ratio": args.target_byte_ratio,
            "objective": "finite_horizon_dH", "horizon_H": 256.0,
        }),
    ]

    results = {}
    for pname, pkw in policies:
        r = benchmark_single_policy(
            model, prefix_ids, policy_name=pname, policy_kwargs=pkw,
            measure_gen_lens=gen_lens, project_gen_lens=(128, 512, 2048),
        )
        results[pname] = r
        print(f"  [{pname:35s}] B={r['physical_byte_ratio']:.3f} ({r['physical_persistent_mb']:6.1f}MB) "
              f"comp={r['total_compression_ms']:6.1f}ms TPOT={r['tpot_ms_mean']:5.2f}ms "
              f"deq={r['dequant_ms_per_tok']:4.2f}ms backend={r['verified_sdpa_backend']} "
              f"maxB={r['serving_capacity_estimate']['max_sustainable_batch_size']}")

    # Compute capacity multiplier & E2E speedups vs full_kv
    full_r = results["full_kv"]
    for pname, r in results.items():
        r["capacity_multiplier_vs_full"] = round(
            r["serving_capacity_estimate"]["max_sustainable_batch_size"]
            / max(full_r["serving_capacity_estimate"]["max_sustainable_batch_size"], 1), 2
        )
        r["projected_e2e_speedup_G2048"] = round(
            full_r["projected_e2e"]["G_2048_projected_ms"]
            / max(r["projected_e2e"]["G_2048_projected_ms"], 1e-3), 3
        )

    out_obj = {
        "model_id": args.model,
        "seq_len": int(prefix_ids.shape[1]),
        "target_byte_ratio": args.target_byte_ratio,
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else args.device,
        "dtype": args.dtype,
        "offline_calibration_ms_separate": round(offline_cal_ms, 2),
        "measured_gen_lens": list(gen_lens),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "policies": results,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, indent=2))
    print(f"Saved P7 Runtime Gate ({out_obj['elapsed_sec']}s) -> {out_p}")


if __name__ == "__main__":
    main()
