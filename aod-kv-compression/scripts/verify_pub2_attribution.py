#!/usr/bin/env python3
"""Replay the stored four-cell allocations and test length handling without loading checkpoints."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, LlamaConfig, LlamaForCausalLM

import run_pub2_attribution as trial


def replay(path):
    protocol = json.loads((path / "protocol.json").read_text())
    assert protocol["runner_sha256"] == trial.digest(Path(trial.__file__))
    preset = protocol["preset"]
    design = trial.DESIGNS[preset]
    cfg = json.loads((path / "calibration.json").read_text())
    records = [json.loads(line) for line in (path / "heldout.jsonl").read_text().splitlines()]
    assert len(records) == design.n_synthetic + design.n_longbench
    for key in ("doc_id", "prefix_sha256", "context_sha256"):
        trial.check_disjoint(cfg["documents"], records, key)
    weights = np.mean([d["depth"] for d in cfg["documents"]], axis=0)
    depth = np.repeat(weights, len(cfg["depth"]) // len(weights))
    frozen = np.mean([d["risks"] for d in cfg["documents"]], axis=0)
    np.testing.assert_array_equal(depth, cfg["depth"])
    np.testing.assert_array_equal(frozen, cfg["risks"])
    dim = 64 if preset == "smoke" else 128
    for row in records:
        assert row["candidate_bytes"] == trial.candidate_bytes(row["prefix_length"] - trial.TAIL, dim)
        for cell, risk in zip(trial.CELLS, (*np.asarray(row["online_risks"]), *frozen), strict=True):
            actual = row["cells"][cell]
            expected = trial.allocate(risk, depth, row["prefix_length"], dim)
            for key in expected:
                assert actual[key] == expected[key], (row["doc_id"], cell, key)
            assert actual["tensor_bytes"] + actual["metadata_bytes"] == actual["persistent_bytes"]
            assert actual["persistent_bytes"] <= actual["cap_bytes"]
            assert len(actual["kl_per_token"]) == trial.SUFFIX and abs(actual["kl_per_token"][0]) <= 1e-6
            assert math.isclose(actual["kl_mean"], np.mean(actual["kl_per_token"]), abs_tol=1e-10)
    assert trial.summarize(records, preset == "smoke") == json.loads((path / "summary.json").read_text())
    print(f"Replayed {len(records)} × 4 plans, all per-token means and all summary statistics.")


def check_rosters():
    for name, design in trial.DESIGNS.items():
        cal, test = trial.suites(design)
        n_ctx = len({row["context_sha256"] for row in test})
        assert n_ctx == (99 if name == "llama8k" else len(test))
        print(f"{name}: {len(cal)} disjoint calibration documents, {len(test)} archived IDs and "
              f"first answers matched, {n_ctx} unique test contexts.")


def check_costs():
    # Validate per-choice byte counts at each actual test length against archived packed caches.
    for name in ("qwen32k", "llama8k"):
        design = trial.DESIGNS[name]
        heads = 112 if name == "qwen32k" else 256
        rows = json.loads((trial.ROOT / "output/pass3" / design.archive).read_text())["per_prompt"]
        for row in rows:
            prefix = row["seq_len"] - trial.SUFFIX
            costs = trial.candidate_bytes(prefix - trial.TAIL, 128)
            for policy in ("alloc_cast_dH_256", "alloc_current_output_error"):
                rec = row["policies"][policy]
                counts = rec["rep_counts"]
                used = sum(b * counts.get(m[0], 0) for b, m in zip(costs, trial.MENU, strict=True))
                used += trial.TAIL * 4 * 128 * heads
                assert used == rec["physical_persistent_bytes"] <= prefix * 128 * heads
        print(f"{name}: reconstructed {2 * len(rows)} archived physical byte counts.")

    # Fixed synthetic risk table. Compare short, long and group-boundary cases to enumeration.
    rng = np.random.default_rng(trial.SEED)
    risks, depth = rng.random((4, len(trial.MENU))), rng.uniform(.5, 1.5, 4)
    plans = []
    for prefix in (973, 1503, 1504, 1505, 8140, 32716):
        costs = trial.candidate_bytes(prefix - trial.TAIL, 128)
        plan = trial.allocate(risks, depth, prefix, 128)
        optimum = min(sum(risks[i, j] * depth[i] for i, j in enumerate(choices))
                      for choices in itertools.product(range(len(trial.MENU)), repeat=4)
                      if sum(costs[j] for j in choices) + trial.TAIL * 4 * 128 * 4 <= prefix * 128 * 4)
        assert math.isclose(plan["weighted_risk"], optimum, abs_tol=1e-12)
        plans.append(tuple(plan["choices"]))
    assert len(set(plans)) > 1
    try:
        trial.allocate(risks, depth, 200, 128)
    except ValueError as e:
        assert "Infeasible" in str(e)
    else:
        raise AssertionError("Infeasible cap accepted")
    print("Six length-specific allocations matched enumeration. Infeasible cap rejected.")


@torch.no_grad()
def check_architectures():
    # Tiny random networks test the hooks, the packing and the causal cache path without any download.
    torch.manual_seed(trial.SEED)
    for config, cls in ((Qwen2Config, Qwen2ForCausalLM), (LlamaConfig, LlamaForCausalLM)):
        model = cls(config(vocab_size=256, hidden_size=256, intermediate_size=320,
                           num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                           max_position_embeddings=2048)).bfloat16().eval()
        ids = torch.randint(0, 256, (1, 1151))
        prefix, suffix = ids[:, :-trial.SUFFIX], ids[:, -trial.SUFFIX:]
        risks, overlays, source, last, dim = trial.profile(model, prefix)
        expected = trial.allocate(risks[1], np.ones(4), prefix.shape[1], dim)
        cache = trial.pack(model, source, overlays, expected)
        via_new = trial.teacher_forced(model, cache, last, suffix)
        old, old_last, stats = trial.compress_prefill_into_packed_cache(
            model, prefix, objective="finite_horizon_dH", horizon_H=trial.HORIZON,
            target_byte_ratio=.25, alloc_mode="online_vectorized")
        assert expected["persistent_bytes"] == stats["physical_persistent_bytes"]
        torch.testing.assert_close(via_new, trial.teacher_forced(model, old, old_last, suffix), rtol=0, atol=0)
        print(f"{cls.__name__}: small random-model online AOD bytes and log probabilities match the original path.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="smoke")
    parser.add_argument("--check-rosters", action="store_true", help="requires pinned LongBench data.zip")
    opts = parser.parse_args()
    if not __debug__:
        parser.error("Verification requires Python assertions")
    if opts.check_rosters:
        check_rosters()
    check_costs()
    check_architectures()
    replay(trial.OUT / opts.run_name)
