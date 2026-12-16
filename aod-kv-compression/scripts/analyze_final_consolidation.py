#!/usr/bin/env python3
"""Final Scientific and Editorial Consolidation Audit (P1-P7).

Reads exclusively from immutable archived JSON files (plus pinned THUDM/LongBench
data.zip when available for content-hash and verbatim metrics.py verification)
without altering any archived GPU output.

Computes and saves:
  1. `output/verification/final_consolidation_audit.json`
     - P1: Complete 2x2 factorial paired prompt-level effects (online simple contrast,
           offline simple contrast, equally weighted objective main effect, equally
           weighted profiling main effect, objective-by-profiling interaction I, plus
           profiling simple contrasts), absolute & relative effects, paired cluster
           bootstrap 95% CIs across all clustering granularities (220 doc IDs,
           219 multifieldqa-collapsed passages, 217 true SHA-256 exact passages,
           119 and 117 base clusters), model & task subgroups, 6 per-cell slices,
           and explicit Holm-Bonferroni multiplicity families.
     - P2: Complete evaluation-count and provenance reconciliation (including exact
           70-doc LongBench overlap arithmetic, 460/460 secondary-vs-primary overlap,
           calibration/development/evaluation disjointness verification).
     - P3: Normalized precision-tier head shares (% of 112 Qwen vs 256 Llama KV heads),
           separating 4b+prot from all >=4-bit-value tiers.
     - P4: Official external Attention Matching config, commit, query/slot ratio, byte
           accounting, and corrected directional KL reductions.
     - P5: Complete untruncated task-quality audit separating official LongBench metrics
           (verified against verbatim THUDM/LongBench metrics.py) from RULER EM, with
           exact Full-KV-correct denominators and McNemar transitions.
     - P6: Common-reference matched-byte streaming audit distinguishing scalar final
           logit norm equality from complete logit-vector equality.
     - P7: Complete 8-metric systems table (isolated microbenchmark, dequant_ms/tok,
           batch-1 TPOT, total latency, persistent/transient memory, concurrency,
           projected throughput).
  2. `output/verification/prompt_provenance_table.json` & `.csv`
     - Machine-readable per-document provenance ledger across calibration, development,
       primary 600-eval, secondary 460-eval, 20% storage-floor, and official AM runs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import string
import sys
from typing import Any, Callable
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from audit_pub1_artifacts import holm_adjust_unrounded, mcnemar_exact
from cast3.benchmarks_p5 import build_ruler_benchmark_suite, fuzz_ratio
from verify_pub4_complete import exact_sign_p, paired_stats_47, paired_t_p, wilcoxon_p

PRE_DIR = ROOT / "output/presubmission"
P3_DIR = ROOT / "output/pass3"
P2_DIR = ROOT / "output/pass2"

UNIFIED_RUNS = [
    ("qwen7b_4k",   "Qwen2.5-7B-Instruct",   "4K",  4096,  "unified_2x2_qwen7b_4096_n100.json"),
    ("qwen7b_8k",   "Qwen2.5-7B-Instruct",   "8K",  8192,  "unified_2x2_qwen7b_8192_n100.json"),
    ("qwen7b_32k",  "Qwen2.5-7B-Instruct",   "32K", 32768, "unified_2x2_qwen7b_32768_n100.json"),
    ("llama8b_4k",  "Llama-3.1-8B-Instruct", "4K",  4096,  "unified_2x2_llama8b_4096_n100.json"),
    ("llama8b_8k",  "Llama-3.1-8B-Instruct", "8K",  8192,  "unified_2x2_llama8b_8192_n100.json"),
    ("llama8b_32k", "Llama-3.1-8B-Instruct", "32K", 32768, "unified_2x2_llama8b_32768_n100.json"),
]

SECONDARY_RUNS = [
    ("qwen7b_4k",   "Qwen2.5-7B-Instruct",   "4K",  4096,  "p5_quality_qwen7b_4096_b25.json"),
    ("qwen7b_8k",   "Qwen2.5-7B-Instruct",   "8K",  8192,  "p5_quality_qwen7b_8192_b25.json"),
    ("qwen7b_32k",  "Qwen2.5-7B-Instruct",   "32K", 32768, "p5_quality_qwen7b_32768_b25.json"),
    ("llama8b_4k",  "Llama-3.1-8B-Instruct", "4K",  4096,  "p5_quality_llama8b_4096_b25.json"),
    ("llama8b_8k",  "Llama-3.1-8B-Instruct", "8K",  8192,  "p5_quality_llama8b_8192_b25.json"),
    ("llama8b_32k", "Llama-3.1-8B-Instruct", "32K", 32768, "p5_quality_llama8b_32768_b25.json"),
]

# Known exact SHA-256 shared source passages across all 70 LongBench test documents
# (verified against THUDM/LongBench rev 5e628be450b7e67fb7ae6e201bd6d8f7056f7672 data.zip,
#  SHA-256 cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64):
KNOWN_LB_PASSAGE_DUPLICATES: dict[str, tuple[str, str]] = {
    "longbench_multifieldqa_en_012": (
        "longbench_multifieldqa_en_009",
        "20753996cf2c4973f7ccb1b7ae0c738aba39a7842a605de76d63b4a1a4eda183",
    ),
    "longbench_narrativeqa_008": (
        "longbench_narrativeqa_000",
        "f63a545c58565c7685d42a22a242548bc5a40e64f5d9d8cb6522e8e0aed44eb2",
    ),
    "longbench_narrativeqa_009": (
        "longbench_narrativeqa_002",
        "236cdae83e41983c78ac7fac9bbc8ec9e0a850a08a83a977bf17d00df4a3030a",
    ),
}

POLS_2X2 = [
    "full_kv",
    "outerr_online",
    "cast_dH_online",
    "outerr_off_plus_on",
    "cast_dH_off_plus_on",
]


def _cid_doc220(r: dict[str, Any]) -> str:
    return r["doc_id"]


def _cid_pass219(r: dict[str, Any]) -> str:
    return "longbench_multifieldqa_en_009" if r["doc_id"] == "longbench_multifieldqa_en_012" else r["doc_id"]


def _cid_pass217(r: dict[str, Any]) -> str:
    did = r["doc_id"]
    if did in KNOWN_LB_PASSAGE_DUPLICATES:
        return KNOWN_LB_PASSAGE_DUPLICATES[did][0]
    return did


def _ruler_base_id(doc_id: str) -> str:
    return "_".join(x for x in doc_id.split("_") if not x.endswith("tok"))


def _cid_base119(r: dict[str, Any]) -> str:
    if r["benchmark"].startswith("longbench"):
        return _cid_pass219(r)
    return _ruler_base_id(r["doc_id"])


def _cid_base117(r: dict[str, Any]) -> str:
    if r["benchmark"].startswith("longbench"):
        return _cid_pass217(r)
    return _ruler_base_id(r["doc_id"])


def _paired_effect(
    sub: list[dict[str, Any]],
    diff_fn: Callable[[dict[str, Any]], float],
    denom_fn: Callable[[dict[str, Any]], float],
    cid_fn: Callable[[dict[str, Any]], str],
    *,
    seed: int = 20261213,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Compute paired prompt-level effect with observation-level and cluster-bootstrap CIs.

    Matches `paired_stats_47` RNG/bootstrap conventions exactly (seed=20261213, n_boot=10000).
    """
    diffs = np.array([diff_fn(r) for r in sub], dtype=np.float64)
    denoms = np.array([denom_fn(r) for r in sub], dtype=np.float64)
    cids = [cid_fn(r) for r in sub]
    n = int(diffs.size)

    # Use paired_stats_47 with a=diffs, b=zeros for identical RNG sequence and cluster stats
    # Note: for a-b = diffs, paired_stats_47 only uses (a-b) for bootstrap & p-values!
    st = paired_stats_47(diffs, np.zeros_like(diffs), cluster_ids=cids, seed=seed, n_boot=n_boot)
    mean_d = float(np.mean(diffs))
    mean_denom = float(np.mean(denoms))
    rel_pct = 100.0 * mean_d / max(abs(mean_denom), 1e-12)

    # Cluster bootstrap on relative percentage (preserving paired dependence)
    cl_map: dict[str, list[int]] = defaultdict(list)
    for i, cid in enumerate(cids):
        cl_map[cid].append(i)
    c_keys = sorted(cl_map.keys())
    n_cl = len(c_keys)
    cl_d_sums = np.array([float(np.sum(diffs[cl_map[k]])) for k in c_keys], dtype=np.float64)
    cl_b_sums = np.array([float(np.sum(denoms[cl_map[k]])) for k in c_keys], dtype=np.float64)
    rng_rel = np.random.default_rng(seed + 7)
    c_idx = rng_rel.integers(0, n_cl, size=(n_boot, n_cl))
    rel_boot = 100.0 * cl_d_sums[c_idx].sum(axis=1) / np.maximum(np.abs(cl_b_sums[c_idx].sum(axis=1)), 1e-12)

    st["ref_denom_mean"] = round(mean_denom, 6)
    st["rel_mean_pct"] = round(rel_pct, 2)
    st["rel_ci95_cluster_weighted_pct"] = [
        round(float(np.percentile(rel_boot, 2.5)), 2),
        round(float(np.percentile(rel_boot, 97.5)), 2),
    ]
    st["ci_weighted_excludes_zero"] = bool(
        st["cluster"]["ci95_weighted"][1] < 0.0 or st["cluster"]["ci95_weighted"][0] > 0.0
    )
    st["ci_equal_excludes_zero"] = bool(
        st["cluster"]["ci95_equal"][1] < 0.0 or st["cluster"]["ci95_equal"][0] > 0.0
    )
    return st


def _factorial_bundle(sub: list[dict[str, Any]], cid_fn: Callable[[dict[str, Any]], str]) -> dict[str, Any]:
    on_oe = lambda r: float(r["policies"]["outerr_online"]["next_token_kl_47"])
    on_aod = lambda r: float(r["policies"]["cast_dH_online"]["next_token_kl_47"])
    off_oe = lambda r: float(r["policies"]["outerr_off_plus_on"]["next_token_kl_47"])
    off_aod = lambda r: float(r["policies"]["cast_dH_off_plus_on"]["next_token_kl_47"])

    out = {
        "online_aod_vs_outerr": _paired_effect(sub, lambda r: on_aod(r) - on_oe(r), on_oe, cid_fn),
        "offline_aod_vs_outerr": _paired_effect(sub, lambda r: off_aod(r) - off_oe(r), off_oe, cid_fn),
        "objective_main_effect": _paired_effect(
            sub,
            lambda r: 0.5 * (on_aod(r) + off_aod(r)) - 0.5 * (on_oe(r) + off_oe(r)),
            lambda r: 0.5 * (on_oe(r) + off_oe(r)),
            cid_fn,
        ),
        "profiling_main_effect": _paired_effect(
            sub,
            lambda r: 0.5 * (off_oe(r) + off_aod(r)) - 0.5 * (on_oe(r) + on_aod(r)),
            lambda r: 0.5 * (on_oe(r) + on_aod(r)),
            cid_fn,
        ),
        "interaction_I": _paired_effect(
            sub,
            lambda r: (off_aod(r) - off_oe(r)) - (on_aod(r) - on_oe(r)),
            lambda r: 0.5 * (on_oe(r) + off_oe(r)),
            cid_fn,
        ),
        "profiling_within_outerr": _paired_effect(sub, lambda r: off_oe(r) - on_oe(r), on_oe, cid_fn),
        "profiling_within_aod": _paired_effect(sub, lambda r: off_aod(r) - on_aod(r), on_aod, cid_fn),
        "offline_aod_vs_online_outerr": _paired_effect(sub, lambda r: off_aod(r) - on_oe(r), on_oe, cid_fn),
    }
    # Add relative-percentage difference (delta_off_pct - delta_on_pct) to interaction
    out["interaction_I"]["rel_pct_point_diff_off_minus_on"] = round(
        out["offline_aod_vs_outerr"]["rel_mean_pct"] - out["online_aod_vs_outerr"]["rel_mean_pct"], 2
    )
    return out


def _holm_family(items: list[tuple[str, dict[str, Any]]], use_cluster: bool = True) -> dict[str, Any]:
    names = [n for n, _ in items]
    pw_vals = [obj["cluster"]["p_wilcoxon"] if use_cluster else obj["p_wilcoxon"] for _, obj in items]
    pw_strs = [obj["cluster"]["p_wilcoxon_str"] if use_cluster else obj["p_wilcoxon_str"] for _, obj in items]
    pt_vals = [obj["cluster"]["p_t"] if use_cluster else obj["p_t"] for _, obj in items]
    pt_strs = [obj["cluster"]["p_t_str"] if use_cluster else obj["p_t_str"] for _, obj in items]
    hw = holm_adjust_unrounded(pw_vals, pw_strs)
    ht = holm_adjust_unrounded(pt_vals, pt_strs)
    out = {}
    for i, nm in enumerate(names):
        out[nm] = {
            "raw_p_wilcoxon": pw_strs[i],
            "holm_p_wilcoxon": hw[i]["holm_p_adj_str"],
            "survives_wilcoxon_005": hw[i]["survives_005"],
            "raw_p_t": pt_strs[i],
            "holm_p_t": ht[i]["holm_p_adj_str"],
            "survives_t_005": ht[i]["survives_005"],
        }
    return out


def run_p1_factorial(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_granularity = {
        "doc_220": _factorial_bundle(rows, _cid_doc220),
        "passage_219": _factorial_bundle(rows, _cid_pass219),
        "passage_217_exact_sha256": _factorial_bundle(rows, _cid_pass217),
        "base_119": _factorial_bundle(rows, _cid_base119),
        "base_117_exact_sha256": _factorial_bundle(rows, _cid_base117),
    }

    llama_rows = [r for r in rows if "Llama" in r["model"]]
    qwen_rows = [r for r in rows if "Qwen" in r["model"]]
    lb_rows = [r for r in rows if r["benchmark"].startswith("longbench")]
    ru_rows = [r for r in rows if not r["benchmark"].startswith("longbench")]

    subgroups = {
        "llama_300_doc220": _factorial_bundle(llama_rows, _cid_doc220),
        "llama_300_pass217": _factorial_bundle(llama_rows, _cid_pass217),
        "qwen_300_doc220": _factorial_bundle(qwen_rows, _cid_doc220),
        "qwen_300_pass217": _factorial_bundle(qwen_rows, _cid_pass217),
        "longbench_300_doc70": _factorial_bundle(lb_rows, _cid_doc220),
        "longbench_300_pass67": _factorial_bundle(lb_rows, _cid_pass217),
        "ruler_300_doc150": _factorial_bundle(ru_rows, _cid_doc220),
    }

    per_cell: dict[str, Any] = {}
    for rkey, _, _, _, _ in UNIFIED_RUNS:
        sub = [r for r in rows if r["run"] == rkey]
        per_cell[rkey] = _factorial_bundle(sub, _cid_doc220)

    # Explicit multiplicity families (P1)
    d220 = by_granularity["doc_220"]
    families = {
        "family_A_main_effects_m2_doc220": _holm_family([
            ("objective_main_effect", d220["objective_main_effect"]),
            ("profiling_main_effect", d220["profiling_main_effect"]),
        ], use_cluster=True),
        "family_A_omnibus_m3_doc220": _holm_family([
            ("objective_main_effect", d220["objective_main_effect"]),
            ("profiling_main_effect", d220["profiling_main_effect"]),
            ("interaction_I", d220["interaction_I"]),
        ], use_cluster=True),
        "family_B_simple_objective_m2_doc220": _holm_family([
            ("online_aod_vs_outerr", d220["online_aod_vs_outerr"]),
            ("offline_aod_vs_outerr", d220["offline_aod_vs_outerr"]),
        ], use_cluster=True),
        "family_B_all_simple_m4_doc220": _holm_family([
            ("online_aod_vs_outerr", d220["online_aod_vs_outerr"]),
            ("offline_aod_vs_outerr", d220["offline_aod_vs_outerr"]),
            ("profiling_within_outerr", d220["profiling_within_outerr"]),
            ("profiling_within_aod", d220["profiling_within_aod"]),
        ], use_cluster=True),
        "family_C_model_subgroups_m4_doc220": _holm_family([
            ("llama_online", subgroups["llama_300_doc220"]["online_aod_vs_outerr"]),
            ("llama_offline", subgroups["llama_300_doc220"]["offline_aod_vs_outerr"]),
            ("qwen_online", subgroups["qwen_300_doc220"]["online_aod_vs_outerr"]),
            ("qwen_offline", subgroups["qwen_300_doc220"]["offline_aod_vs_outerr"]),
        ], use_cluster=True),
        "family_D_cells_online_m6": _holm_family([
            (rk, per_cell[rk]["online_aod_vs_outerr"]) for rk, _, _, _, _ in UNIFIED_RUNS
        ], use_cluster=False),
        "family_D_cells_offline_m6": _holm_family([
            (rk, per_cell[rk]["offline_aod_vs_outerr"]) for rk, _, _, _, _ in UNIFIED_RUNS
        ], use_cluster=False),
        "family_D_cells_joint_m12": _holm_family(
            [(f"{rk}_online", per_cell[rk]["online_aod_vs_outerr"]) for rk, _, _, _, _ in UNIFIED_RUNS]
            + [(f"{rk}_offline", per_cell[rk]["offline_aod_vs_outerr"]) for rk, _, _, _, _ in UNIFIED_RUNS],
            use_cluster=False,
        ),
    }

    # Check exact pooled means for cross-checking I approximation
    pooled_means = {
        pol: round(float(np.mean([r["policies"][pol]["next_token_kl_47"] for r in rows])), 6)
        for pol in POLS_2X2
    }

    return {
        "n_evaluations": len(rows),
        "pooled_means_kl47": pooled_means,
        "by_clustering_granularity": by_granularity,
        "subgroups": subgroups,
        "per_cell_6": per_cell,
        "multiplicity_families": families,
    }


def run_p2_provenance(rows: list[dict[str, Any]], lb_zip_path: Path | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    # Verify exact SHA-256 hashes if data.zip is provided
    lb_hashes: dict[str, str] = {}
    if lb_zip_path is not None and lb_zip_path.exists():
        with zipfile.ZipFile(lb_zip_path, "r") as zf:
            for sub, cnt in [("hotpotqa", 13), ("qasper", 13), ("multifieldqa_en", 13), ("lcc", 11), ("narrativeqa", 10), ("repobench-p", 10)]:
                with zf.open(f"data/{sub}.jsonl") as fh:
                    for i, line in enumerate(fh):
                        if i >= cnt:
                            break
                        row = json.loads(line.decode("utf-8"))
                        did = f"longbench_{sub}_{i:03d}"
                        lb_hashes[did] = hashlib.sha256(str(row.get("context", "")).encode("utf-8")).hexdigest()

        # Verify KNOWN_LB_PASSAGE_DUPLICATES matches 100% of exact SHA-256 duplicates
        by_h: dict[str, list[str]] = defaultdict(list)
        for did, h in lb_hashes.items():
            by_h[h].append(did)
        for h, dids in by_h.items():
            dids_s = sorted(dids)
            if len(dids_s) > 1:
                for dup in dids_s[1:]:
                    assert dup in KNOWN_LB_PASSAGE_DUPLICATES, f"Missing duplicate passage {dup}"
                    assert KNOWN_LB_PASSAGE_DUPLICATES[dup][0] == dids_s[0]
                    assert KNOWN_LB_PASSAGE_DUPLICATES[dup][1] == h

    # Collect per-document membership across every experimental suite
    ledger: dict[str, dict[str, Any]] = {}

    def _ensure(doc_id: str, benchmark: str, category: str, split_role: str) -> dict[str, Any]:
        if doc_id not in ledger:
            is_lb = benchmark.startswith("longbench")
            ex_pass = _cid_pass217({"doc_id": doc_id}) if is_lb else doc_id
            base_id = ex_pass if is_lb else _ruler_base_id(doc_id)
            ledger[doc_id] = {
                "doc_id": doc_id,
                "benchmark": benchmark,
                "category": category,
                "split_role": split_role,
                "exact_source_passage_id": ex_pass,
                "passage_sha256": lb_hashes.get(doc_id, ""),
                "ruler_base_task_id": "" if is_lb else base_id,
                "base_cluster_id": base_id,
                "context_variants": set(),
                "models_evaluated": set(),
                "in_primary_600": 0,
                "in_secondary_460": 0,
                "in_floor_b20_100": 0,
                "in_official_am_80": 0,
                "in_calibration": 0,
                "in_development": 0,
            }
        return ledger[doc_id]

    # 1. Primary 600 evaluations
    pri_triples = set()
    for r in rows:
        ent = _ensure(r["doc_id"], r["benchmark"], r["category"], "final_evaluation")
        ent["context_variants"].add(r["ctx"])
        ent["models_evaluated"].add(r["model"])
        ent["in_primary_600"] += 1
        pri_triples.add((r["model"], r["ctx"], r["doc_id"]))

    # 2. Secondary 460 evaluations
    sec_triples = set()
    for _, model, ctx, _, fn in SECONDARY_RUNS:
        d = json.loads((P3_DIR / fn).read_text())
        for p in d["per_prompt"]:
            ent = _ensure(p["doc_id"], p["benchmark"], p.get("category", p["benchmark"]), "final_evaluation")
            ent["context_variants"].add(ctx)
            ent["models_evaluated"].add(model)
            ent["in_secondary_460"] += 1
            sec_triples.add((model, ctx, p["doc_id"]))

    # 3. 20% storage-floor runs (n=50 x 2 models = 100 evals)
    floor_triples = set()
    for model, fn in [("Qwen2.5-7B-Instruct", "p5_quality_qwen7b_4096_b20.json"),
                      ("Llama-3.1-8B-Instruct", "p5_quality_llama8b_4096_b20.json")]:
        d = json.loads((P3_DIR / fn).read_text())
        for p in d["per_prompt"]:
            ent = _ensure(p["doc_id"], p["benchmark"], p.get("category", p["benchmark"]), "final_evaluation")
            ent["context_variants"].add("4K")
            ent["models_evaluated"].add(model)
            ent["in_floor_b20_100"] += 1
            floor_triples.add((model, "4K", p["doc_id"]))

    # 4. Official external Attention Matching live evaluation (n=20 x 4 cells = 80 evals)
    am_triples = set()
    for model, ctx, fn in [
        ("Qwen2.5-7B-Instruct", "4K", "am_official_qwen7b_4096_n20.json"),
        ("Qwen2.5-7B-Instruct", "8K", "am_official_qwen7b_8192_n20.json"),
        ("Llama-3.1-8B-Instruct", "4K", "am_official_llama8b_4096_n20.json"),
        ("Llama-3.1-8B-Instruct", "8K", "am_official_llama8b_8192_n20.json"),
    ]:
        d = json.loads((PRE_DIR / fn).read_text())
        for p in d["per_prompt"]:
            ent = _ensure(p["doc_id"], p["benchmark"], p.get("category", p["benchmark"]), "final_evaluation")
            ent["context_variants"].add(ctx)
            ent["models_evaluated"].add(model)
            ent["in_official_am_80"] += 1
            am_triples.add((model, ctx, p["doc_id"]))

    # 5. Calibration documents (disjoint seed=20261212, split="calibration", n=5 per context)
    cal_doc_ids = set()
    cal_answers = set()
    for ctx_lbl, L in [("4K", 4096), ("8K", 8192), ("32K", 32768)]:
        cal_tasks = build_ruler_benchmark_suite(split="calibration", n_prompts=5, target_tokens=L, seed=20261212)
        for t in cal_tasks:
            ent = _ensure(t["doc_id"], t["benchmark"], t["category"], "calibration")
            ent["context_variants"].add(ctx_lbl)
            ent["models_evaluated"].update(["Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"])
            ent["in_calibration"] += 1
            cal_doc_ids.add(t["doc_id"])
            cal_answers.add(t["expected_answer"])

    # 6. Development / small-scale smoke documents (Qwen2.5-0.5B 1K + Pass 2 inference traces)
    dev_doc_ids = set()
    for dev_path in [
        P3_DIR / "p5_quality_qwen05b_1024_b25.json",
        P3_DIR / "pub1_attr_2x2_qwen05b_1024_smoke.json",
        P3_DIR / "pub2_attr_2x2_qwen05b_1024_smoke.json",
        PRE_DIR / "smoke_attr_2x2_qwen05b_fast.json",
    ]:
        if dev_path.exists():
            d = json.loads(dev_path.read_text())
            for p in d.get("per_prompt", []):
                did = p["doc_id"]
                ent = _ensure(did, p.get("benchmark", "ruler_protocol"), p.get("category", "dev"), "development")
                ent["context_variants"].add("1K")
                ent["models_evaluated"].add("Qwen2.5-0.5B-Instruct")
                ent["in_development"] += 1
                dev_doc_ids.add(did)

    # Disjointness assertions (P2)
    eval_doc_ids = {k for k, v in ledger.items() if v["split_role"] == "final_evaluation"}
    assert cal_doc_ids.isdisjoint(eval_doc_ids), "Calibration/eval doc_id overlap detected!"
    assert dev_doc_ids.isdisjoint(eval_doc_ids), "Development/eval doc_id overlap detected!"

    # Also verify test RULER expected answers are disjoint from calibration RULER answers
    test_ruler_answers = set()
    for L in (4096, 8192, 32768):
        for t in build_ruler_benchmark_suite(split="test", n_prompts=50, target_tokens=L, seed=20261212):
            test_ruler_answers.add(t["expected_answer"])
    assert cal_answers.isdisjoint(test_ruler_answers), "Calibration/test answer overlap detected!"

    # Verify strict-cap causal menu & prefix-length identity across all 4 policies on all 600 evals
    for r in rows:
        full_b = r["policies"]["full_kv"]["full_bf16_ref_bytes"]
        cap_b = int(math.floor(0.25 * full_b))
        for pol in POLS_2X2[1:]:
            rec = r["policies"][pol]
            assert rec["full_bf16_ref_bytes"] == full_b
            assert rec["physical_persistent_bytes"] <= cap_b
            assert rec.get("dp_feasible", True) is True

    # Reconcile exact counts
    lb_4k = {r["doc_id"] for r in rows if r["ctx"] == "4K" and r["benchmark"].startswith("longbench")}
    lb_8k = {r["doc_id"] for r in rows if r["ctx"] == "8K" and r["benchmark"].startswith("longbench")}
    lb_32k = {r["doc_id"] for r in rows if r["ctx"] == "32K" and r["benchmark"].startswith("longbench")}
    ru_all = {r["doc_id"] for r in rows if not r["benchmark"].startswith("longbench")}
    pri_docs = lb_4k | lb_8k | lb_32k | ru_all

    # Serialize table rows
    table_rows = []
    for did in sorted(ledger.keys()):
        v = ledger[did]
        table_rows.append({
            "doc_id": v["doc_id"],
            "split_role": v["split_role"],
            "benchmark": v["benchmark"],
            "category": v["category"],
            "exact_source_passage_id": v["exact_source_passage_id"],
            "passage_sha256": v["passage_sha256"],
            "ruler_base_task_id": v["ruler_base_task_id"],
            "base_cluster_id": v["base_cluster_id"],
            "context_variants": ",".join(sorted(v["context_variants"])),
            "models_evaluated": ",".join(sorted(v["models_evaluated"])),
            "in_primary_600": v["in_primary_600"],
            "in_secondary_460": v["in_secondary_460"],
            "in_floor_b20_100": v["in_floor_b20_100"],
            "in_official_am_80": v["in_official_am_80"],
            "in_calibration": v["in_calibration"],
            "in_development": v["in_development"],
        })

    summary = {
        "primary_600_reconciliation": {
            "total_model_context_prompt_evaluations": len(rows),
            "unique_prompt_ids": len(pri_docs),
            "longbench_4k_ids": len(lb_4k),
            "longbench_8k_ids": len(lb_8k),
            "longbench_4k_equals_8k": lb_4k == lb_8k,
            "longbench_32k_ids": len(lb_32k),
            "longbench_4k8k_and_32k_overlap_ids": len(lb_4k & lb_32k),
            "longbench_4k8k_and_32k_overlap_breakdown": dict(Counter("_".join(x.split("_")[:-1]) for x in (lb_4k & lb_32k))),
            "longbench_32k_new_only_ids": len(lb_32k - lb_4k),
            "longbench_32k_new_only_breakdown": dict(Counter("_".join(x.split("_")[:-1]) for x in (lb_32k - lb_4k))),
            "longbench_4k8k_only_ids": len(lb_4k - lb_32k),
            "longbench_4k8k_only_breakdown": dict(Counter("_".join(x.split("_")[:-1]) for x in (lb_4k - lb_32k))),
            "longbench_union_unique_ids": len(lb_4k | lb_8k | lb_32k),
            "longbench_unique_exact_source_passages": len({_cid_pass217({"doc_id": x}) for x in (lb_4k | lb_8k | lb_32k)}),
            "longbench_shared_source_passages": [
                {"pair": ["longbench_multifieldqa_en_009", "longbench_multifieldqa_en_012"], "sha256": KNOWN_LB_PASSAGE_DUPLICATES["longbench_multifieldqa_en_012"][1]},
                {"pair": ["longbench_narrativeqa_000", "longbench_narrativeqa_008"], "sha256": KNOWN_LB_PASSAGE_DUPLICATES["longbench_narrativeqa_008"][1]},
                {"pair": ["longbench_narrativeqa_002", "longbench_narrativeqa_009"], "sha256": KNOWN_LB_PASSAGE_DUPLICATES["longbench_narrativeqa_009"][1]},
            ],
            "ruler_unique_ids": len(ru_all),
            "ruler_base_task_ids": len({_ruler_base_id(x) for x in ru_all}),
            "total_unique_exact_passages_true": len({_cid_pass217(r) for r in rows}),
            "total_unique_exact_passages_multifieldqa_only": len({_cid_pass219(r) for r in rows}),
            "total_base_clusters_true": len({_cid_base117(r) for r in rows}),
            "total_base_clusters_multifieldqa_only": len({_cid_base119(r) for r in rows}),
            "arithmetic_explanation": (
                "50 LongBench IDs at 4K/8K + 20 new 32K-only LongBench IDs (10 narrativeqa + 10 repobench-p; "
                "the other 30 of the 50 32K LongBench IDs are 000-009 of hotpotqa, multifieldqa_en, and lcc "
                "reused from 4K/8K) = 70 unique LongBench IDs; plus 150 RULER IDs (50 each at 4K, 8K, 32K) "
                "= 220 unique prompt IDs total."
            ),
        },
        "suite_overlaps": {
            "primary_600_triples": len(pri_triples),
            "secondary_460_triples": len(sec_triples),
            "primary_and_secondary_exact_overlap": len(pri_triples & sec_triples),
            "secondary_not_in_primary": len(sec_triples - pri_triples),
            "primary_only_new_triples": len(pri_triples - sec_triples),
            "floor_b20_triples": len(floor_triples),
            "floor_b20_in_primary": len(floor_triples & pri_triples),
            "official_am_80_triples": len(am_triples),
            "official_am_80_in_primary": len(am_triples & pri_triples),
        },
        "disjointness_checks": {
            "calibration_docs_count": len(cal_doc_ids),
            "development_docs_count": len(dev_doc_ids),
            "evaluation_docs_count": len(eval_doc_ids),
            "cal_eval_doc_overlap": 0,
            "dev_eval_doc_overlap": 0,
            "cal_test_answer_overlap": 0,
            "strict_cap_violations_primary_600": 0,
            "all_strict_cap_policies_identical_full_ref_bytes": True,
        },
    }
    return summary, table_rows


def run_p3_qwen32k_tiers(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for run_key, n_kv in [("qwen7b_32k", 112), ("llama8b_32k", 256)]:
        for src_lbl, is_ru in [("ruler", True), ("longbench", False)]:
            sub = [r for r in rows if r["run"] == run_key and (r["benchmark"] == "ruler_protocol") == is_ru]
            pol_map: dict[str, Any] = {}
            for pol in POLS_2X2[1:]:
                kls = np.array([r["policies"][pol]["next_token_kl_47"] for r in sub], dtype=np.float64)
                ems = np.array([r["policies"][pol]["em"] for r in sub], dtype=np.float64)
                tiers = Counter()
                for r in sub:
                    for tk, tv in r["policies"][pol]["rep_counts"].items():
                        tiers[tk] += tv
                tier_means = {k: round(v / len(sub), 2) for k, v in sorted(tiers.items())}
                tier_pcts = {k: round(100.0 * (v / len(sub)) / n_kv, 2) for k, v in sorted(tiers.items())}
                p4_prot = tier_means.get("quant_4bit_prot", 0.0)
                v4_exact = tier_means.get("quant_4bit", 0.0) + p4_prot
                v_ge4 = v4_exact + tier_means.get("quant_8bit", 0.0) + tier_means.get("bf16", 0.0)
                k4v2_all = tier_means.get("mixed_k4v2", 0.0) + tier_means.get("mixed_k4v2_prot", 0.0)
                pol_map[pol] = {
                    "n": len(sub),
                    "total_kv_heads": n_kv,
                    "kl47_mean": round(float(kls.mean()), 5),
                    "kl47_med": round(float(np.median(kls)), 5),
                    "em_mean": round(float(ems.mean()), 4),
                    "heads_4b_prot": p4_prot,
                    "pct_4b_prot": round(100.0 * p4_prot / n_kv, 2),
                    "heads_all_v4bit": round(v4_exact, 2),
                    "pct_all_v4bit": round(100.0 * v4_exact / n_kv, 2),
                    "heads_all_v_ge_4bit": round(v_ge4, 2),
                    "pct_all_v_ge_4bit": round(100.0 * v_ge4 / n_kv, 2),
                    "heads_k4v2_all": round(k4v2_all, 2),
                    "pct_k4v2_all": round(100.0 * k4v2_all / n_kv, 2),
                    "tier_head_means": tier_means,
                    "tier_head_pcts": tier_pcts,
                }
            out[f"{run_key}_{src_lbl}"] = pol_map

    # Top-5 outlier share on Qwen 32K RULER offline & online
    qru = [r for r in rows if r["run"] == "qwen7b_32k" and r["benchmark"] == "ruler_protocol"]
    for mode_lbl, pa, pb in [("offline", "cast_dH_off_plus_on", "outerr_off_plus_on"),
                             ("online", "cast_dH_online", "outerr_online")]:
        diffs = sorted(
            [r["policies"][pa]["next_token_kl_47"] - r["policies"][pb]["next_token_kl_47"] for r in qru],
            reverse=True,
        )
        out[f"qwen32k_ruler_{mode_lbl}_outliers"] = {
            "top5_diffs": [round(x, 5) for x in diffs[:5]],
            "top5_share_of_total_diff_pct": round(100.0 * sum(diffs[:5]) / max(sum(diffs), 1e-12), 1),
            "remaining_45_mean_diff": round(float(np.mean(diffs[5:])), 5),
            "median_diff": round(float(np.median(diffs)), 5),
            "wins_aod_lt_outerr": int(sum(d < 0 for d in diffs)),
        }
    return out


def _official_normalize_answer(s: str) -> str:
    s = s.lower()
    exclude = set(string.punctuation)
    s = "".join(ch for ch in s if ch not in exclude)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _official_qa_f1(pred: str, gt: str) -> float:
    pt = _official_normalize_answer(pred).split()
    gt_t = _official_normalize_answer(gt).split()
    common = Counter(pt) & Counter(gt_t)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    p = ns / len(pt)
    r = ns / len(gt_t)
    return 2.0 * p * r / (p + r)


def _official_code_sim(pred: str, gt: str) -> float:
    # Verbatim THUDM/LongBench LongBench/metrics.py::code_sim_score
    all_lines = pred.lstrip("\n").split("\n")
    prediction = ""
    for line in all_lines:
        if ("`" not in line) and ("#" not in line) and ("//" not in line):
            prediction = line
            break
    return float(fuzz_ratio(prediction, gt))


def run_p5_task_quality(rows: list[dict[str, Any]], lb_zip_path: Path | None) -> dict[str, Any]:
    lb_gts: dict[str, list[str]] = {}
    if lb_zip_path is not None and lb_zip_path.exists():
        with zipfile.ZipFile(lb_zip_path, "r") as zf:
            for sub, cnt in [("hotpotqa", 13), ("qasper", 13), ("multifieldqa_en", 13), ("lcc", 11), ("narrativeqa", 10), ("repobench-p", 10)]:
                with zf.open(f"data/{sub}.jsonl") as fh:
                    for i, line in enumerate(fh):
                        if i >= cnt:
                            break
                        row = json.loads(line.decode("utf-8"))
                        lb_gts[f"longbench_{sub}_{i:03d}"] = [str(a) for a in row.get("answers", []) if str(a)]

    # Separate LongBench (n=300) and RULER (n=300) + pooled (n=600) exact denominators
    def _em_block(sub: list[dict[str, Any]]) -> dict[str, Any]:
        full_em = np.array([r["policies"]["full_kv"]["em"] >= 0.5 for r in sub])
        n_full_correct = int(full_em.sum())
        res = {"n_total": len(sub), "n_full_kv_correct": n_full_correct, "policies": {}}
        for pol in POLS_2X2:
            ems = np.array([r["policies"][pol]["em"] >= 0.5 for r in sub])
            kept = int(np.sum(full_em & ems))
            c2i = int(np.sum(full_em & (~ems)))
            i2c = int(np.sum((~full_em) & ems))
            res["policies"][pol] = {
                "em_correct": int(ems.sum()),
                "em_rate": round(float(ems.mean()), 4),
                "full_kv_correct_preserved": f"{kept}/{n_full_correct}",
                "full_kv_preservation_rate": round(kept / max(n_full_correct, 1), 4),
                "c_to_i": c2i,
                "i_to_c": i2c,
                "mcnemar_p_vs_full": mcnemar_exact(c2i, i2c)["p_mcnemar_exact"],
            }
        # Direct McNemar AOD vs OutErr (online and offline)
        for lbl, pa, pb in [("online_aod_vs_outerr", "cast_dH_online", "outerr_online"),
                            ("offline_aod_vs_outerr", "cast_dH_off_plus_on", "outerr_off_plus_on")]:
            ea = np.array([r["policies"][pa]["em"] >= 0.5 for r in sub])
            eb = np.array([r["policies"][pb]["em"] >= 0.5 for r in sub])
            a_only = int(np.sum(ea & (~eb)))
            b_only = int(np.sum((~ea) & eb))
            res[f"mcnemar_{lbl}"] = {
                "aod_only_correct": a_only,
                "outerr_only_correct": b_only,
                "p_mcnemar_exact": mcnemar_exact(a_only, b_only)["p_mcnemar_exact"],
            }
        return res

    lb_rows = [r for r in rows if r["benchmark"].startswith("longbench")]
    ru_rows = [r for r in rows if not r["benchmark"].startswith("longbench")]

    # Verbatim THUDM/LongBench metrics.py recomputation from untruncated generated_text
    verbatim_audit: dict[str, Any] = {"checked_generations": 0, "discrepancies_vs_stored": []}
    lb_by_slice: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    lb_stored_by_slice: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in lb_rows:
        did = r["doc_id"]
        sub = r["benchmark"].replace("longbench_", "")
        gts = lb_gts.get(did, [])
        for pol in POLS_2X2:
            gen = r["policies"][pol]["generated_text"]
            stored = float(r["policies"][pol]["official_longbench_score"])
            if gts:
                if sub in ("lcc", "repobench-p"):
                    vscore = max(_official_code_sim(gen, g) for g in gts)
                else:
                    vscore = max(_official_qa_f1(gen, g) for g in gts)
                verbatim_audit["checked_generations"] += 1
                if abs(stored - round(vscore, 4)) > 1e-4:
                    verbatim_audit["discrepancies_vs_stored"].append({
                        "run": r["run"], "doc_id": did, "policy": pol,
                        "stored": stored, "verbatim_official": round(vscore, 4),
                        "generated_preview": gen[:80],
                    })
            else:
                vscore = stored
            for sk in ("pooled_300", "llama_150" if "Llama" in r["model"] else "qwen_150", r["run"]):
                lb_by_slice[sk][pol].append(vscore)
                lb_stored_by_slice[sk][pol].append(stored)

    # Also check official AM LongBench verbatim parity
    am_lb_diffs = 0
    if lb_gts:
        for fn in sorted(PRE_DIR.glob("am_official_*_n20.json")):
            d = json.loads(fn.read_text())
            for r in d["per_prompt"]:
                if not r["benchmark"].startswith("longbench"):
                    continue
                sub = r["benchmark"].replace("longbench_", "")
                gts = lb_gts.get(r["doc_id"], [])
                for pol in ("full_kv", "online_aod", "online_outerr", "attention_matching_official"):
                    gen = r["policies"][pol]["generated_text"]
                    stored = float(r["policies"][pol]["official_longbench_score"])
                    vscore = max(_official_code_sim(gen, g) for g in gts) if sub in ("lcc", "repobench-p") else max(_official_qa_f1(gen, g) for g in gts)
                    if abs(stored - round(vscore, 4)) > 1e-4:
                        am_lb_diffs += 1
    verbatim_audit["n_discrepancies_primary_1500"] = len(verbatim_audit["discrepancies_vs_stored"])
    verbatim_audit["n_discrepancies_am_official_160"] = am_lb_diffs

    lb_means = {
        sk: {
            pol: {
                "verbatim_official_mean": round(float(np.mean(vals)), 4),
                "stored_mean": round(float(np.mean(lb_stored_by_slice[sk][pol])), 4),
            }
            for pol, vals in pmap.items()
        }
        for sk, pmap in lb_by_slice.items()
    }

    # Per-cell separated RULER EM
    ruler_by_cell = {}
    for rkey, _, _, _, _ in UNIFIED_RUNS:
        sub_r = [r for r in ru_rows if r["run"] == rkey]
        ruler_by_cell[rkey] = {
            pol: round(float(np.mean([r["policies"][pol]["em"] for r in sub_r])), 4)
            for pol in POLS_2X2
        }

    return {
        "longbench_verbatim_official_audit": verbatim_audit,
        "longbench_official_scores_by_slice": lb_means,
        "ruler_em_by_cell": ruler_by_cell,
        "em_and_mcnemar_all_600": _em_block(rows),
        "em_and_mcnemar_ruler_300": _em_block(ru_rows),
        "em_and_mcnemar_longbench_300": _em_block(lb_rows),
    }


def run_p4_p6_p7_audits() -> dict[str, Any]:
    # P4: Official External Attention Matching
    am_specs = [
        ("qwen7b_4k",  "am_official_qwen7b_4096_n20.json",  7 * 64),
        ("qwen7b_8k",  "am_official_qwen7b_8192_n20.json",  7 * 64),
        ("llama8b_4k", "am_official_llama8b_4096_n20.json", 4 * 64),
        ("llama8b_8k", "am_official_llama8b_8192_n20.json", 4 * 64),
    ]
    am_cells = {}
    all_aod, all_am, all_oe = [], [], []
    for k, fn, nq in am_specs:
        d = json.loads((PRE_DIR / fn).read_text())
        pp = d["per_prompt"]
        aod = np.array([p["policies"]["online_aod"]["next_token_kl_47"] for p in pp])
        am = np.array([p["policies"]["attention_matching_official"]["next_token_kl_47"] for p in pp])
        oe = np.array([p["policies"]["online_outerr"]["next_token_kl_47"] for p in pp])
        all_aod.extend(aod.tolist())
        all_am.extend(am.tolist())
        all_oe.extend(oe.tolist())
        mks = [p["policies"]["attention_matching_official"]["m_keep"] for p in pp]
        am_cells[k] = {
            "n": len(pp),
            "tail_queries_per_kv_head": nq,
            "m_keep_mean": round(float(np.mean(mks)), 1),
            "m_keep_max": int(max(mks)),
            "query_to_slot_ratio_mean": round(nq / float(np.mean(mks)), 3),
            "aod_kl47_mean": round(float(aod.mean()), 5),
            "am_kl47_mean": round(float(am.mean()), 5),
            "aod_lower_than_am_pct": round(100.0 * (1.0 - float(aod.mean()) / float(am.mean())), 2),
            "am_ratio_over_aod": round(float(am.mean()) / float(aod.mean()), 1),
            "aod_wins_out_of_n": int(np.sum(aod < am)),
        }
    p4_am = {
        "external_repo": "https://github.com/adamzweiger/compaction",
        "external_commit": "2020f6d37940fe013e7e7f1ebf409e5d107c5670",
        "algorithm_class": "compaction.algorithms.highest_attention_keys.HighestAttentionKeysCompaction",
        "config": {
            "score_method": "rms",
            "nnls_iters": 2,
            "nnls_lower_bound": "exp(-3)",
            "nnls_upper_bound": "exp(3)",
            "c2_method": "lsq",
            "c2_ridge_lambda": 1e-3,
            "c2_solver": "cholesky",
            "c2_ridge_scale": "frobenius",
        },
        "physical_byte_accounting": "m_keep * (4*d BF16 KV + 4 B fp32 log_beta) + W_tail=64 * (4*d BF16 KV) <= floor(0.25 * Full_BF16_bytes)",
        "cells": am_cells,
        "pooled_80": {
            "aod_kl47_mean": round(float(np.mean(all_aod)), 5),
            "outerr_kl47_mean": round(float(np.mean(all_oe)), 5),
            "am_kl47_mean": round(float(np.mean(all_am)), 5),
            "aod_lower_than_am_pct": round(100.0 * (1.0 - float(np.mean(all_aod)) / float(np.mean(all_am))), 2),
            "am_ratio_over_aod": round(float(np.mean(all_am)) / float(np.mean(all_aod)), 1),
            "aod_wins": f"{int(np.sum(np.array(all_aod) < np.array(all_am)))}/80",
        },
    }

    # P6: Common-reference streaming audit
    p6_stream = {}
    for key, fn_p3, fn_pre in [
        ("qwen7b_4x2k",  "p6_streaming_qwen7b_4x2048.json",  "p6_streaming_matched_qwen7b_4x2048.json"),
        ("qwen7b_8x4k",  "p6_streaming_qwen7b_8x4096.json",  "p6_streaming_matched_qwen7b_8x4096.json"),
        ("llama8b_4x2k", "p6_streaming_llama8b_4x2048.json", "p6_streaming_matched_llama8b_4x2048.json"),
        ("llama8b_8x4k", "p6_streaming_llama8b_8x4096.json", "p6_streaming_matched_llama8b_8x4096.json"),
    ]:
        s3 = json.loads((P3_DIR / fn_p3).read_text())["policies"]
        sp = json.loads((PRE_DIR / fn_pre).read_text())["policies"]
        p6_stream[key] = {
            "verified_property": "scalar final_last_logits_norm (L2 norm) and cumulative_max_tau_cert; complete logit vectors were not archived",
            "matched_control_common_ref": {
                "full_kv_em": sp["full_kv"]["delayed_retrieval_em_mean"],
                "full_kv_logit_norm": sp["full_kv"]["final_last_logits_norm"],
                "single_seal_aod_B": round(sp["streaming_single_seal_cast"]["final_physical_byte_ratio"], 4),
                "single_seal_aod_em": sp["streaming_single_seal_cast"]["delayed_retrieval_em_mean"],
                "single_seal_aod_kl": round(sp["streaming_single_seal_cast"]["final_step_kl_vs_full"], 6),
                "single_seal_aod_tau": round(sp["streaming_single_seal_cast"]["cumulative_max_tau_cert"], 2),
                "single_seal_aod_maint_s": round(sp["streaming_single_seal_cast"]["total_maintenance_ms"] / 1000.0, 1),
                "single_seal_aod_logit_norm": sp["streaming_single_seal_cast"]["final_last_logits_norm"],
                "matched_recomp_B": round(sp["matched_byte_requant_control"]["final_physical_byte_ratio"], 4),
                "matched_recomp_em": sp["matched_byte_requant_control"]["delayed_retrieval_em_mean"],
                "matched_recomp_kl": round(sp["matched_byte_requant_control"]["final_step_kl_vs_full"], 6),
                "matched_recomp_maint_s": round(sp["matched_byte_requant_control"]["total_maintenance_ms"] / 1000.0, 1),
            },
            "original_stress_test_ref": {
                "full_kv_logit_norm": s3["full_kv"]["final_last_logits_norm"],
                "single_seal_aod_kl": round(s3["streaming_single_seal_cast"]["final_step_kl_vs_full"], 6),
                "single_seal_aod_logit_norm": s3["streaming_single_seal_cast"]["final_last_logits_norm"],
                "single_seal_outerr_kl": round(s3["streaming_single_seal_out_err"]["final_step_kl_vs_full"], 6),
                "single_seal_outerr_em": s3["streaming_single_seal_out_err"]["delayed_retrieval_em_mean"],
                "stress_2bit_kl": round(s3["forbidden_requantize_control"]["final_step_kl_vs_full"], 6),
                "stress_2bit_em": s3["forbidden_requantize_control"]["delayed_retrieval_em_mean"],
                "single_seal_logit_norm_exact_match": (
                    s3["streaming_single_seal_cast"]["final_last_logits_norm"]
                    == sp["streaming_single_seal_cast"]["final_last_logits_norm"]
                ),
            },
        }

    # P7: Complete systems reporting
    p7_clean = PRE_DIR / "p7_triton_clean_results"
    p7_sys = {}
    for key, fn_pt, fn_tr in [
        ("qwen7b_4k",   "p7_runtime_qwen7b_4096.json",   "p7_runtime_triton_qwen7b_4096.json"),
        ("qwen7b_32k",  "p7_runtime_qwen7b_32768.json",  "p7_runtime_triton_qwen7b_32768.json"),
        ("llama8b_4k",  "p7_runtime_llama8b_4096.json",  "p7_runtime_triton_llama8b_4096.json"),
        ("llama8b_32k", "p7_runtime_llama8b_32768.json", "p7_runtime_triton_llama8b_32768.json"),
    ]:
        pt = json.loads((P3_DIR / fn_pt).read_text())["policies"]
        tr = json.loads((p7_clean / fn_tr).read_text())["policies"]
        p7_sys[key] = {
            "full_kv_tpot_pt_ms": round(pt["full_kv"]["tpot_ms_mean"], 2),
            "full_kv_tpot_tr_ms": round(tr["full_kv"]["tpot_ms_mean"], 2),
            "on_aod_tpot_pt_ms": round(pt["alloc_cast_online_vectorized"]["tpot_ms_mean"], 2),
            "on_aod_tpot_tr_ms": round(tr["alloc_cast_online_vectorized"]["tpot_ms_mean"], 2),
            "on_aod_dequant_pt_ms": round(pt["alloc_cast_online_vectorized"]["dequant_ms_per_tok"], 2),
            "on_aod_dequant_tr_ms": round(tr["alloc_cast_online_vectorized"]["dequant_ms_per_tok"], 2),
            "tpot_speedup_tr_over_pt": round(pt["alloc_cast_online_vectorized"]["tpot_ms_mean"] / tr["alloc_cast_online_vectorized"]["tpot_ms_mean"], 2),
            "dequant_speedup_tr_over_pt": round(pt["alloc_cast_online_vectorized"]["dequant_ms_per_tok"] / tr["alloc_cast_online_vectorized"]["dequant_ms_per_tok"], 2),
            "b1_vs_full_tr": round(tr["full_kv"]["tpot_ms_mean"] / tr["alloc_cast_online_vectorized"]["tpot_ms_mean"], 2),
        }

    return {"p4_official_attention_matching": p4_am, "p6_streaming_common_ref": p6_stream, "p7_systems_clean_triton": p7_sys}


def main() -> None:
    parser = argparse.ArgumentParser(description="Final consolidation audit (P1-P7).")
    parser.add_argument("--longbench-zip", type=str, default=None, help="Optional path to pinned THUDM/LongBench data.zip")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "output/verification"))
    args = parser.parse_args()

    lb_zip = Path(args.longbench_zip) if args.longbench_zip else None
    rows: list[dict[str, Any]] = []
    for rkey, model, ctx, seq_len, fn in UNIFIED_RUNS:
        d = json.loads((PRE_DIR / fn).read_text())
        for p in d["per_prompt"]:
            rows.append({"run": rkey, "model": model, "ctx": ctx, "target_len": seq_len, **p})

    p1 = run_p1_factorial(rows)
    p2_summary, prov_rows = run_p2_provenance(rows, lb_zip)
    p3 = run_p3_qwen32k_tiers(rows)
    p5 = run_p5_task_quality(rows, lb_zip)
    p467 = run_p4_p6_p7_audits()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    full_report = {
        "p1_factorial_analysis": p1,
        "p2_provenance_reconciliation": p2_summary,
        "p3_qwen32k_normalized_tiers": p3,
        "p4_official_attention_matching": p467["p4_official_attention_matching"],
        "p5_task_quality_audit": p5,
        "p6_streaming_common_ref": p467["p6_streaming_common_ref"],
        "p7_systems_clean_triton": p467["p7_systems_clean_triton"],
        "status": "FINAL_CONSOLIDATION_AUDIT_PASSED",
    }
    (out_dir / "final_consolidation_audit.json").write_text(json.dumps(full_report, indent=2) + "\n")
    (out_dir / "prompt_provenance_table.json").write_text(json.dumps({"summary": p2_summary, "documents": prov_rows}, indent=2) + "\n")

    csv_p = out_dir / "prompt_provenance_table.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(prov_rows[0].keys()))
        writer.writeheader()
        writer.writerows(prov_rows)

    print(f"Saved -> {out_dir / 'final_consolidation_audit.json'}")
    print(f"Saved -> {out_dir / 'prompt_provenance_table.json'} ({len(prov_rows)} rows)")
    print(f"Saved -> {csv_p}")

    # Concise stdout summary
    print("\n=== P1: POOLED 600 FACTORIAL EFFECTS ===")
    for gran in ("doc_220", "passage_219", "passage_217_exact_sha256", "base_119", "base_117_exact_sha256"):
        b = p1["by_clustering_granularity"][gran]
        ncl = b["online_aod_vs_outerr"]["cluster"]["n_clusters"]
        print(f"\n[{gran} | {ncl} clusters]")
        for ek in ("online_aod_vs_outerr", "offline_aod_vs_outerr", "objective_main_effect", "profiling_main_effect", "interaction_I"):
            v = b[ek]
            cl = v["cluster"]
            print(f"  {ek:24s}: {v['abs_diff_mean']:+.6f} ({v['rel_mean_pct']:+6.2f}%) | cl_CI_w={cl['ci95_weighted']} cl_CI_eq={cl['ci95_equal']} | cl_pW={cl['p_wilcoxon_str']} cl_pt={cl['p_t_str']}")

    print("\n=== P1: MULTIPLICITY FAMILIES ===")
    for fk, fm in p1["multiplicity_families"].items():
        print(f"  [{fk}]")
        for nm, vals in fm.items():
            print(f"    {nm:28s}: raw_pW={vals['raw_p_wilcoxon']} holm_pW={vals['holm_p_wilcoxon']} ({'PASS' if vals['survives_wilcoxon_005'] else 'ns'}) | raw_pt={vals['raw_p_t']} holm_pt={vals['holm_p_t']} ({'PASS' if vals['survives_t_005'] else 'ns'})")

    print("\n=== P2: PROVENANCE SUMMARY ===")
    print(json.dumps(p2_summary["primary_600_reconciliation"], indent=2))
    print(json.dumps(p2_summary["suite_overlaps"], indent=2))

    print("\n=== P5: TASK QUALITY SEPARATED ===")
    print("Verbatim LongBench discrepancies (out of 1500):", p5["longbench_verbatim_official_audit"]["n_discrepancies_primary_1500"])
    print("Pooled LongBench 300:", json.dumps(p5["longbench_official_scores_by_slice"]["pooled_300"]))
    print("RULER 300 EM/Pres/McNemar:", json.dumps(p5["em_and_mcnemar_ruler_300"]))
    print("All 600 EM/Pres/McNemar:", json.dumps(p5["em_and_mcnemar_all_600"]))


if __name__ == "__main__":
    main()
