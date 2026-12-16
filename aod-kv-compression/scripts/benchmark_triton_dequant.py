#!/usr/bin/env python3
"""Parity and Latency Microbenchmark: Pure-PyTorch vs. Fused Triton Group-32 Dequantization.

Runs on CUDA (comparing PyTorch vs. Triton directly) or CPU/MPS (verifying fallback &
seal-time projection-skip bitwise parity on realistic 4K/8K/32K KV head blocks).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cast3.packed_cache import (
    build_packed_head_block,
    pack_tensor_gpu,
    project_admissible_values_gpu,
    unpack_tensor_gpu,
)
from cast3.triton_dequant import HAS_TRITON, triton_unpack_tensor


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs. Triton Group-32 KV Dequantization")
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--n-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=32)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    out_dtype = torch.bfloat16 if device.type != "mps" else torch.float16
    torch.manual_seed(20261214)

    results = {
        "device": str(device),
        "has_triton": bool(HAS_TRITON and device.type == "cuda"),
        "seq_len": args.seq_len,
        "n_kv_heads": args.n_kv_heads,
        "head_dim": args.head_dim,
        "n_layers": args.n_layers,
        "cases": [],
    }

    for bits, axis, label in [(2, 0, "K_2bit"), (4, 0, "K_4bit"), (8, 0, "K_8bit"), (2, 1, "V_2bit"), (4, 1, "V_4bit")]:
        X = torch.randn((args.seq_len, args.head_dim), dtype=out_dtype, device=device)
        pkt = pack_tensor_gpu(X, bits=bits, axis=axis, group_size=32)

        ref = unpack_tensor_gpu(pkt, out_dtype=out_dtype)
        tri = triton_unpack_tensor(pkt, out_dtype=out_dtype)
        max_abs_err = float((ref.float() - tri.float()).abs().max().item())
        assert max_abs_err <= 1e-3, f"Parity mismatch on {label}: {max_abs_err}"

        # Warmup
        for _ in range(3):
            _ = unpack_tensor_gpu(pkt, out_dtype=out_dtype)
            _ = triton_unpack_tensor(pkt, out_dtype=out_dtype)
        _sync(device)

        t0 = time.perf_counter()
        for _ in range(args.iters):
            _ = unpack_tensor_gpu(pkt, out_dtype=out_dtype)
        _sync(device)
        pt_ms = (time.perf_counter() - t0) * 1000.0 / args.iters

        t0 = time.perf_counter()
        for _ in range(args.iters):
            _ = triton_unpack_tensor(pkt, out_dtype=out_dtype)
        _sync(device)
        tri_ms = (time.perf_counter() - t0) * 1000.0 / args.iters

        est_full_model_pt_ms = pt_ms * args.n_kv_heads * args.n_layers
        est_full_model_tri_ms = tri_ms * args.n_kv_heads * args.n_layers
        rec = {
            "label": label,
            "bits": bits,
            "axis": axis,
            "max_abs_parity_err": round(max_abs_err, 8),
            "pytorch_ms_per_head": round(pt_ms, 4),
            "triton_ms_per_head": round(tri_ms, 4),
            "speedup": round(pt_ms / max(tri_ms, 1e-9), 2),
            "est_model_pytorch_ms": round(est_full_model_pt_ms, 2),
            "est_model_triton_ms": round(est_full_model_tri_ms, 2),
        }
        results["cases"].append(rec)
        print(f"  {label:8s}: parity={max_abs_err:.2e}  PyTorch={pt_ms:.3f}ms/h  Triton={tri_ms:.3f}ms/h  speedup={rec['speedup']:.2f}x")

    # Verify seal-time needs_value_projection skip preserves 0.0 bitwise parity!
    K_t = torch.randn((args.seq_len, args.head_dim), dtype=out_dtype, device=device)
    V_t = torch.randn((args.seq_len, args.head_dim), dtype=out_dtype, device=device)
    blk = build_packed_head_block(K_t, V_t, rep_name="mixed_k4v2", bits_k=4, bits_v=2, overlay_dtype=out_dtype)
    _, V_fast = blk.reconstruct(out_dtype)
    V_always_proj = project_admissible_values_gpu(unpack_tensor_gpu(blk.v_packed, out_dtype=out_dtype), blk.M_val)
    proj_skip_err = float((V_fast.float() - V_always_proj.float()).abs().max().item())
    assert proj_skip_err == 0.0, f"Projection skip mismatch: {proj_skip_err}"
    results["projection_skip_check"] = {
        "needs_value_projection": blk.needs_value_projection,
        "bitwise_parity_err": proj_skip_err,
    }
    print(f"  Projection-skip parity check: needs_proj={blk.needs_value_projection}, bitwise_err={proj_skip_err}")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
