#!/usr/bin/env python3
"""Fixed objective × profiling control for teacher-forced KL. See pub2-factorial.md."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import sys
from zipfile import ZipFile

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from cast3.allocator import solve_exact_discrete_mckp
from cast3.benchmarks_p5 import build_ruler_benchmark_suite
from cast3.eval_corpus import format_verified_eval_prompt
from cast3.inference_integration import _apply_rope_pair
from cast3.packed_cache import PackedCASTQuantCache, build_packed_head_block, use_packed_cast_attention
from cast3.pass3_allocator_and_baselines import (
    UNIFORM_CANDIDATE_SPECS, compress_prefill_into_packed_cache, profile_head_uniform_candidates_gpu,
)
from run_pass3_p5_live_quality import measure_calibration_depth_weights


@dataclass(frozen=True)
class Design:
    model: str
    revision: str
    max_tokens: int
    n_synthetic: int
    n_longbench: int
    archive: str


DESIGNS = {
    "qwen32k": Design("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28",
                      32768, 30, 0, "p5_quality_qwen7b_32768_b25.json"),
    "llama8k": Design("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659",
                      8192, 50, 50, "p5_quality_llama8b_8192_b25.json"),
    "smoke": Design("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775",
                    1024, 5, 0, "p5_quality_qwen05b_1024_b25.json"),
}
SEED, N_CAL, HORIZON, GROUP, TAIL, SUFFIX, N_BOOT = 20261212, 5, 256, 32, 64, 48, 10000
MENU = tuple(UNIFORM_CANDIDATE_SPECS)
PROTECTION = "cast_contribution_weighted"
LB_REV = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
LB_SHA = "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"
OUT = ROOT / "output/pub2/attribution"
CELLS = ("current_online", "aod_online", "current_offline_guided", "aod_offline_guided")
CONTRASTS = {
    "aod_minus_current_online": (-1, 1, 0, 0),
    "aod_minus_current_offline_guided": (0, 0, -1, 1),
    "offline_guided_minus_online_current": (-1, 0, 1, 0),
    "offline_guided_minus_online_aod": (0, -1, 0, 1),
    "combined_minus_current_online": (-1, 0, 0, 1),
    "objective_difference_offline_minus_online": (1, -1, -1, 1),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, record):
    with path.open("x") as f:
        json.dump(record, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def longbench_tasks(download):
    path = ROOT / "cast-3/hf/hub/datasets--THUDM--LongBench/snapshots" / LB_REV / "data.zip"
    if not path.is_file():
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download("THUDM/LongBench", "data.zip", revision=LB_REV,
                                   repo_type="dataset", local_files_only=not download))
    if digest(path) != LB_SHA:
        raise ValueError("LongBench archive SHA-256 mismatch")
    # Mirror the original hybrid loader without executing a remote dataset script
    # or silently falling back to synthetic data on download failure.
    with ZipFile(path) as z:
        for subset, n in (("hotpotqa", 13), ("qasper", 13), ("multifieldqa_en", 13), ("lcc", 11)):
            with z.open(f"data/{subset}.jsonl") as stream:
                for i in range(n):
                    row = json.loads(next(stream))
                    context, answer = row["context"], str(row["answers"][0])
                    yield dict(doc_id=f"longbench_{subset}_{i:03d}", benchmark=f"longbench_{subset}",
                               context=context, expected_answer=answer,
                               answer_anchor=answer if answer in context else context[:120],
                               question=row["input"] + "\nAnswer concisely with ONLY the exact answer.")


def suites(design, download=False):
    def synthetic(split, n):
        return build_ruler_benchmark_suite(split=split, n_prompts=n,
                                            target_tokens=design.max_tokens, seed=SEED)
    cal = synthetic("calibration", N_CAL)
    test = list(longbench_tasks(download)) if design.n_longbench else []
    test += synthetic("test", design.n_synthetic)
    for task in cal + test:
        task["context_sha256"] = sha256(task["context"].encode()).hexdigest()
    if len({t["doc_id"] for t in cal + test}) != N_CAL + design.n_synthetic + design.n_longbench:
        raise ValueError("Missing or duplicate document ID")
    check_disjoint(cal, test, "context_sha256")
    # Only use input metadata to check that the archived prompt roster was restored.
    archive = json.loads((ROOT / "output/pass3" / design.archive).read_text())
    for t, old in zip(test, archive["per_prompt"], strict=True):
        if (t["doc_id"], t["expected_answer"]) != (old["doc_id"], old["expected_answer"]):
            raise ValueError(f"Prompt mismatch at {t['doc_id']}")
        t["archived_length"] = old["seq_len"]
    return cal, test


def check_disjoint(cal, test, key):
    ids = {t[key] for t in cal}
    if len(ids) != N_CAL or ids.intersection(t[key] for t in test):
        raise ValueError(f"Repeated calibration document or leakage in {key}")


def tokenize(task, tokenizer, design):
    formatted = format_verified_eval_prompt(tokenizer, task, design.max_tokens)
    ids = formatted["input_ids"]
    if not formatted["question_preserved"] or not formatted["chat_boundaries_preserved"]:
        raise ValueError(f"Prompt formatting error at {task['doc_id']}")
    if ids.shape[1] != task.get("archived_length", ids.shape[1]) or not 480 <= ids.shape[1] <= design.max_tokens:
        raise ValueError(f"Unexpected length for {task['doc_id']}: {ids.shape[1]}")
    prefix = ids[:, :-SUFFIX]
    info = {k: task[k] for k in ("doc_id", "benchmark", "context_sha256")}
    info.update(prefix_sha256=sha256(prefix.numpy().astype("<i8").tobytes()).hexdigest(),
                prefix_length=prefix.shape[1], answer_in_context=bool(formatted["answer_in_context"]),
                suffix_ids=ids[0, -SUFFIX:].tolist())
    return info, prefix


def candidate_bytes(length, dim):
    """Compute costs from history length alone before seeing any risk data."""
    def packed(rows, cols, bits):
        return rows * math.ceil(cols / GROUP) * (GROUP * bits // 8 + 4)

    full = length * dim * 4
    costs = []
    for _, bk, bv, protect in MENU:
        base = full if bk == bv == 16 else packed(dim, length, bk) + packed(length, dim, bv)
        token_cost = 4 * dim + 4
        count = max(1, min(length, (round(full * protect) - 16) // token_cost))
        costs.append(base + 32 + (16 + count * token_cost if protect else 0))
    return costs


@torch.no_grad()
def profile(model, prefix):
    """One common prefill. Only observation queries from the exact tail enter profiling."""
    cfg = model.config
    nq, nk = cfg.num_attention_heads, cfg.num_key_value_heads
    dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // nq
    groups = nq // nk
    length = prefix.shape[1] - TAIL
    queries, rotary = {}, {}

    def capture_rotary(layer, args, kwargs):
        cos, sin = kwargs["position_embeddings"]
        rotary[layer.layer_idx] = (cos[:, length:], sin[:, length:])

    def capture_query(i):
        def hook(module, args, out):
            q = out[:, length:, :].reshape(1, TAIL, nq, dim).transpose(1, 2)
            queries[i] = _apply_rope_pair(q, q[:, :1], *rotary.pop(i))[0][0]
        return hook

    with ExitStack() as stack:
        for i, layer in enumerate(model.model.layers):
            attn = layer.self_attn
            stack.callback(attn.register_forward_pre_hook(capture_rotary, with_kwargs=True).remove)
            stack.callback(attn.q_proj.register_forward_hook(capture_query(i)).remove)
        source, last, _ = compress_prefill_into_packed_cache(model, prefix, alloc_mode="full_kv")
    costs = candidate_bytes(length, dim)
    rows, overlays = [], []
    for i in range(cfg.num_hidden_layers):
        k, v = source.get_tail_kv(i)
        for h in range(nk):
            q = queries[i][h * groups:(h + 1) * groups].reshape(-1, dim)
            candidates = profile_head_uniform_candidates_gpu(
                k[0, h, :length], v[0, h, :length], q, 1 / math.sqrt(dim), group_size=GROUP,
                prot_strategy=PROTECTION, horizons=(HORIZON,), candidate_specs=MENU,
            )["candidates"]
            if [c["persistent_bytes"] for c in candidates] != costs:
                raise ValueError("Profiler disagrees with the length-based cost table")
            rows.append([(c["cal_out_err"], c["cal_dH_by_H"][str(HORIZON)]) for c in candidates])
            overlays.append([c["prot_idx"] for c in candidates])
    return np.asarray(rows, dtype=np.float64).transpose(2, 0, 1), overlays, source, last, dim


def allocate(risks, depth, prefix_length, dim):
    """Re-solve the same discrete problem for the actual prefix length in all four cells."""
    heads = len(depth)
    if risks.shape != (heads, len(MENU)) or not np.isfinite(risks).all():
        raise ValueError("Missing or nonfinite risk")
    costs = candidate_bytes(prefix_length - TAIL, dim)
    tail_bytes = TAIL * dim * 4 * heads
    cap = prefix_length * dim * heads  # 1/4 of the two BF16 arrays
    classes = [[(cost, float(w * row[j]), j) for j, cost in enumerate(costs)]
               for w, row in zip(depth, risks, strict=True)]
    solution = solve_exact_discrete_mckp(classes, cap - tail_bytes)
    if not solution["feasible"] or not solution["exact"]:
        raise ValueError("Infeasible or state-limited allocation. Stop before evaluating.")
    return dict(choices=solution["choices"], cap_bytes=cap,
                persistent_bytes=tail_bytes + solution["optimal_bytes"],
                weighted_risk=solution["optimal_risk"])


def pack(model, source, overlays, plan):
    """Build a fresh cache with the very same protection indices for any shared choice."""
    cfg = model.config
    cache = PackedCASTQuantCache(config=cfg)
    length = source.get_seq_length() - TAIL
    for i in range(cfg.num_hidden_layers):
        k, v = source.get_tail_kv(i)
        blocks = []
        for h in range(cfg.num_key_value_heads):
            head = i * cfg.num_key_value_heads + h
            j = plan["choices"][head]
            name, bk, bv, _ = MENU[j]
            block = build_packed_head_block(
                k[0, h, :length], v[0, h, :length], rep_name=name, bits_k=bk, bits_v=bv,
                group_size=GROUP, prot_idx=overlays[head][j], overlay_dtype=torch.bfloat16,
            )
            if bk == bv == 16:  # A contiguous slice could otherwise retain the full layer.
                block.k_exact = block.k_exact.clone()
                block.v_exact = block.v_exact.clone()
            blocks.append(block)
        kt, vt = cache.update(k[:, :, length:].clone(), v[:, :, length:].clone(), i)
        cache.seal_layer_block(i, blocks, kt, vt)
    cache.logical_seq_len = length + TAIL
    mem = cache.measure_physical_memory_bytes()
    used = mem["persistent_allocated_bytes"]
    if used != plan["persistent_bytes"] or used > plan["cap_bytes"]:
        raise ValueError(f"Packed storage disagrees with the allocation: {used} bytes")
    plan.update(metadata_bytes=mem["metadata_bytes"], tensor_bytes=used - mem["metadata_bytes"])
    return cache


def teacher_forced(model, cache, last, suffix):
    start = cache.get_seq_length()
    pos = torch.arange(start, start + SUFFIX, device=suffix.device).unsqueeze(0)
    with use_packed_cast_attention(model, cache):
        logits = model(input_ids=suffix, position_ids=pos, past_key_values=cache, use_cache=True).logits
    # As in the archive, token 1 uses the common uncompressed last-prefix logit.
    return torch.log_softmax(torch.cat([last, logits[0, :-1]], 0).float(), dim=-1)


@torch.no_grad()
def evaluate(model, info, prefix, frozen, depth):
    online, overlays, source, last, dim = profile(model, prefix)
    info["online_risks"] = online.tolist()
    info["candidate_bytes"] = candidate_bytes(prefix.shape[1] - TAIL, dim)
    info["cells"] = {}
    suffix = torch.tensor([info["suffix_ids"]], device=prefix.device)
    predictions = {}
    for name, risks in zip(CELLS, (*online, *frozen), strict=True):
        plan = allocate(risks, depth, prefix.shape[1], dim)
        cache = pack(model, source, overlays, plan)
        predictions[name] = teacher_forced(model, cache, last, suffix)
        info["cells"][name] = plan
        del cache
    ref = teacher_forced(model, source, last, suffix)
    for name, lp in predictions.items():
        kl = (ref.exp() * (ref - lp)).sum(-1).cpu().double()
        if kl[0].abs() > 1e-6 or not torch.isfinite(kl).all():
            raise ValueError("Unexpected teacher-forced KL")
        info["cells"][name].update(kl_per_token=kl.tolist(), kl_mean=kl.mean().item())
    return info


def summarize(rows, smoke=False):
    kl = np.array([[r["cells"][c]["kl_mean"] for c in CELLS] for r in rows])
    _, idx = np.unique([r["context_sha256"] for r in rows], return_inverse=True)
    counts = np.bincount(idx)
    report = dict(n_prompts=len(rows), n_unique_contexts=len(counts),
                  mean_kl=dict(zip(CELLS, kl.mean(axis=0).tolist())),
                  max_bytes_used_fraction={c: max(r["cells"][c]["persistent_bytes"] /
                                                 (4 * r["cells"][c]["cap_bytes"]) for r in rows)
                                          for c in CELLS})
    if smoke:
        report["status"] = "small-model functionality check only"
        return report
    # Resample whole source contexts. Preserve the prompt-weighted estimand.
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(counts), size=(N_BOOT, len(counts)))
    contrasts = {}
    for label, coeff in CONTRASTS.items():
        diff = kl @ np.asarray(coeff)
        sums = np.bincount(idx, weights=diff)
        means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
        n_pos, n_neg = int((sums > 0).sum()), int((sums < 0).sum())
        n = n_pos + n_neg
        p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(n_pos, n_neg) + 1)) / (2 ** n))
        contrasts[label] = dict(mean_difference=float(diff.mean()),
                                context_bootstrap_ci95=np.quantile(means, [.025, .975]).tolist(),
                                context_sign_p=p, positive=n_pos, negative=n_neg, ties=len(counts) - n)
    adjusted = 0.0
    for rank, rec in enumerate(sorted(contrasts.values(), key=lambda r: r["context_sign_p"])):
        adjusted = max(adjusted, min(1.0, (len(contrasts) - rank) * rec["context_sign_p"]))
        rec["within_configuration_holm_p"] = adjusted
    report["contrasts"] = contrasts
    return report


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset", choices=DESIGNS)
    parser.add_argument("--download", action="store_true", help="allow downloading pinned snapshots")
    parser.add_argument("--run-name", help="new directory name below output/pub2/attribution")
    parser.add_argument("--smoke-device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    design = DESIGNS[args.preset]
    smoke = args.preset == "smoke"
    device = args.smoke_device if smoke else "cuda"
    if not smoke and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        parser.error("Large-model presets require a BF16-capable CUDA GPU")
    run_name = args.run_name or args.preset
    if run_name in ("", ".", "..") or Path(run_name).name != run_name:
        parser.error("Use a single directory name")
    dest = OUT / run_name
    if dest.exists():
        parser.error("Output already exists. Use a new --run-name to preserve prior results.")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    cal, test = suites(design, args.download)
    opts = dict(revision=design.revision, local_files_only=not args.download)
    tokenizer = AutoTokenizer.from_pretrained(design.model, **opts)
    model = AutoModelForCausalLM.from_pretrained(design.model, dtype=torch.bfloat16, **opts).to(device).eval()
    if model.dtype != torch.bfloat16:
        raise ValueError("BF16 model required")
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / "protocol.json", dict(
        preset=args.preset, design=asdict(design), seed=SEED, n_calibration=N_CAL,
        horizon=HORIZON, group=GROUP, tail=TAIL, suffix=SUFFIX, byte_cap_ratio=.25,
        menu=MENU, protection=PROTECTION, cells=CELLS, contrasts=CONTRASTS, bootstrap_draws=N_BOOT,
        longbench_revision=LB_REV if design.n_longbench else None,
        longbench_sha256=LB_SHA if design.n_longbench else None, device=device,
        gpu=torch.cuda.get_device_name() if device == "cuda" else None, dtype="bfloat16",
        python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
        numpy=np.__version__, runner_sha256=digest(Path(__file__)),
    ))
    calibration, weights, tables = [], [], []
    for task in cal:
        info, ids = tokenize(task, tokenizer, design)
        ids = ids.to(device)
        w = measure_calibration_depth_weights(model, ids, eps=.5, n_probe_layers=6)
        weights.append([w[i] for i in range(model.config.num_hidden_layers)])
        tables.append(profile(model, ids)[0])
        calibration.append(dict(**info, depth=weights[-1], risks=tables[-1].tolist()))
        print("Calibrated", task["doc_id"], flush=True)
    depth = np.repeat(np.mean(weights, axis=0), model.config.num_key_value_heads)
    frozen = np.mean(tables, axis=0)
    depth.setflags(write=False)
    frozen.setflags(write=False)
    save(dest / "calibration.json", dict(documents=calibration, depth=depth.tolist(), risks=frozen.tolist()))
    # Freeze the calibration result before tokenizing or scoring any test prompt.
    heldout = [tokenize(task, tokenizer, design) for task in test]
    check_disjoint(calibration, [info for info, _ in heldout], "prefix_sha256")
    rows = []
    with (dest / "heldout.jsonl").open("x") as stream:
        for info, ids in heldout:
            row = evaluate(model, info, ids.to(device), frozen, depth)
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            stream.flush()
            rows.append(row)
            print(f"Evaluated {len(rows)}/{len(test)}", info["doc_id"], flush=True)
    summary = summarize(rows, smoke)
    save(dest / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
