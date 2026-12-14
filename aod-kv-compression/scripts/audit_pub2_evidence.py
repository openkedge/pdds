#!/usr/bin/env python3
"""Check the frozen local evidence and recompute inference statistics without a GPU.

The default run requires only the checked-in JSONs, NumPy and SciPy. With
--longbench-zip, also revalidate the source context digests and evaluation splits.
Only --create-manifest needs Git history. It verifies each immutable file against
the original Git blob before recording SHA-256 digests and source metadata.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha1, sha256
from difflib import SequenceMatcher
import string
import json
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/pub2"
MANIFEST = OUT / "raw-archive-manifest.json"
COMMIT = "e5a13ef97ba6af263b636ee04dffb7a292113812"
LBSHA = "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"
LBREV = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
MODELS = ("qwen7b", "llama8b")
LENGTHS = (4096, 8192, 32768)
SEED, NBOOT = 20261213, 10000
AOD, CURRENT = "alloc_cast_dH_256", "alloc_current_output_error"
OFFLINE = "alloc_cast_offline_plus_online_prot"
CANDIDATES = (AOD, "alloc_cast_contrib_weighted", OFFLINE)
CONTROLS = (CURRENT, "uniform_k4v2", "kvtuner_layerwise", "ratequant_waterfilling")
SCORED = (*CANDIDATES, *CONTROLS, "full_kv")
sys.path.insert(0, str(ROOT / "src"))
from cast3.benchmarks_p5 import build_ruler_benchmark_suite


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def preview_score(r, key, answers):
    """Recompute the historical approximation, including its local LCC convention."""
    pred = r["policies"][key]["generated_preview"]
    if r["benchmark"] == "longbench_lcc":
        lines = pred.lstrip("\n").split("\n")
        line = next((s for s in lines if s.strip() and not any(t in s for t in ("`", "#", "//"))), lines[0])
        return max(SequenceMatcher(None, line, ref).ratio() for ref in answers)
    def words(s):
        s = s.lower().translate(str.maketrans("", "", string.punctuation))
        return Counter(re.sub(r"\b(?:a|an|the)\b", " ", s).split())
    a = words(pred)
    best = 0.
    for answer in answers:
        b = words(answer)
        best = max(best, 2*(a & b).total()/max(1, a.total()+b.total()))
    return best


def source_data(lbzip):
    """Check full source strings locally. Publish only IDs, digests and counts."""
    require(sha256(lbzip.read_bytes()).hexdigest() == LBSHA, "Wrong LongBench data.zip")
    splits = {"calibration": [], "validation": [], "test": []}
    answers = {}
    with ZipFile(lbzip) as z:
        for sub in ("hotpotqa", "qasper", "multifieldqa_en", "lcc"):
            for i, line in enumerate(z.open(f"data/{sub}.jsonl")):
                if i >= (11 if sub == "lcc" else 13):
                    break
                row = json.loads(line)
                answers[f"longbench_{sub}_{i:03d}"] = row["answers"]
                splits["test"].append(dict(doc_id=f"longbench_{sub}_{i:03d}",
                    context=row["context"], question=row["input"], expected_answer=row["answers"][0]))
    for length in LENGTHS:
        for split in splits:
            count = (30 if length == 32768 else 50) if split == "test" else 1
            splits[split].extend(build_ruler_benchmark_suite(
                split=split, target_tokens=length, n_prompts=count, seed=20261212))
    overlaps = {}
    for left, right in (("calibration", "validation"), ("calibration", "test"), ("validation", "test")):
        overlaps[left + "_vs_" + right] = {
            key: len({x[key] for x in splits[left]} & {x[key] for x in splits[right]})
            for key in ("doc_id", "context", "question", "expected_answer")}
    require(not any(n for v in overlaps.values() for n in v.values()), "Observed exact cross-split reuse")
    refs = {x["doc_id"]: x["expected_answer"] for x in splits["test"]}
    approx = {}
    for run, rows in load_runs().items():
        require(all(refs[r["doc_id"]] == r["expected_answer"] for r in rows), "Prompt reference mismatch")
        lb = [r for r in rows if r["doc_id"] in answers]
        if lb:
            approx[run] = {key: round(float(np.mean([preview_score(r, key, answers[r["doc_id"]])
                                                    for r in lb])), 4) for key in SCORED}
    return dict(longbench_revision=LBREV, data_zip_sha256=LBSHA, approximate_preview_scores=approx,
        split_sizes={k: len(v) for k,v in splits.items()}, exact_overlap=overlaps,
        context_sha256={x["doc_id"]: sha256(x["context"].encode()).hexdigest() for x in splits["test"]})


def create_manifest(lbzip):
    groups = ["atlas", "oracle", "sensitivity", "inference", "pass2", "pass3"]
    report = subprocess.check_output(["git", "ls-tree", "-r", COMMIT, "--",
        *(f"output/{g}" for g in groups), "src/cast3", "scripts"], cwd=ROOT, text=True)
    files = []
    for entry in report.splitlines():
        header, path = entry.split("\t")
        if path.startswith("scripts/") and not path.startswith(("scripts/run_", "scripts/cast3_geometry", "scripts/analyze_")):
            continue
        if path.endswith("p0_pass2_audit.json"):
            continue  # derived report with machine-specific timings
        content = (ROOT / path).read_bytes()
        git_id = sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        require(git_id == header.split()[-1], f"File differs from archive: {path}")
        group = path.split("/")[1] if path.startswith("output/") else "code"
        row = dict(path=path, group=group, bytes=len(content), sha256=sha256(content).hexdigest(),
                   git_blob=git_id)
        if group in ("pass2", "pass3") and any(m in path for m in MODELS) and "offline_7b8b" not in path:
            data = json.loads(content)
            row.update(model=data["model_id"], model_revision=data.get("revision") or
                       data.get("retrieval_audit", {}).get("revision"), recorded_seed=data.get("seed"))
        files.append(row)
    for group, expected in (("pass2", 16), ("pass3", 24)):
        require(sum(r["group"] == group and "model" in r for r in files) == expected, "Run count")
    save(MANIFEST, dict(archive_git_commit=COMMIT, source=source_data(lbzip), files=files))


def verify_manifest(lbzip):
    manifest = json.loads(MANIFEST.read_text())
    require(manifest["archive_git_commit"] == COMMIT, "Unexpected archive commit")
    for item in manifest["files"]:
        payload = (ROOT / item["path"]).read_bytes()
        require(len(payload) == item["bytes"] and sha256(payload).hexdigest() == item["sha256"],
                f"Archive verification failed for {item['path']}")
    if lbzip:
        require(source_data(lbzip) == manifest["source"], "Source data no longer matches")
    return manifest


def load_runs():
    runs = {}
    for model in MODELS:
        for length in LENGTHS:
            path = ROOT / f"output/pass3/p5_quality_{model}_{length}_b25.json"
            rows = json.loads(path.read_text())["per_prompt"]
            require(len(set(x["doc_id"] for x in rows)) == len(rows) == (30 if length == 32768 else 100),
                    f"Unexpected test IDs in {path}")
            runs[f"{model}_{length // 1024}k"] = rows
    return runs


def diff(rows, a=AOD, b=CURRENT):
    return np.array([r["policies"][a]["next_token_kl"] - r["policies"][b]["next_token_kl"] for r in rows])


def paired(x):
    nz = x[np.abs(x) > 1e-12]
    n_win = int((nz < 0).sum())
    method = "exact" if len(nz) <= 50 else "approx"
    return dict(n=len(x), mean_delta=float(x.mean()), median_delta=float(np.median(x)),
                wins=n_win, ties=len(x)-len(nz), losses=len(nz)-n_win,
                wilcoxon=float(stats.wilcoxon(nz, method=method).pvalue) if len(nz) else 1.,
                sign=float(stats.binomtest(n_win, len(nz)).pvalue) if len(nz) else 1.,
                paired_t=float(stats.ttest_1samp(x, 0).pvalue))


def holm(ps):
    p = np.array(ps)
    order = np.argsort(p)
    adjusted = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted[np.argsort(order)].tolist()


def per_cell(runs):
    cells = {}
    for run, rows in runs.items():
        contrasts = []
        for a in CANDIDATES:
            for b in CONTROLS:
                x = diff(rows, a, b)
                rng = np.random.default_rng(SEED)
                boot = rng.choice(x, size=(NBOOT, len(rows))).mean(axis=1)
                contrasts.append(dict(a=a, b=b, **paired(x),
                                      ci95=np.percentile(boot, [2.5, 97.5]).tolist()))
        cells[run] = contrasts
    for test in ("wilcoxon", "sign"):
        for family in [*[v for v in cells.values()], [v[0] for v in cells.values()],
                       [r for v in cells.values() for r in v]]:
            for row, adj in zip(family, holm([r[test] for r in family])):
                row[f"{test}_holm_{len(family)}"] = adj
    return cells


def clustered(rows, a, b, keys):
    d = diff(rows, a, b)
    groups = defaultdict(list)
    for key, value in zip(keys, d, strict=True):
        groups[key].append(value)
    sums = np.array([np.sum(groups[k]) for k in sorted(groups)])
    counts = np.array([len(groups[k]) for k in sorted(groups)])
    rng = np.random.default_rng(SEED)
    # Reproduce the original generator sequence, which drew observation indices first.
    rng.integers(len(rows), size=(NBOOT, len(rows)))
    ix = rng.integers(len(groups), size=(NBOOT, len(groups)))
    sample_means = sums[ix].sum(axis=1) / counts[ix].sum(axis=1)
    return dict(cluster_tests=paired(sums/counts), observation_mean=float(d.mean()),
                weighted_ci95=np.percentile(sample_means, [2.5, 97.5]).tolist())


def preview_counts(rows, policies=None):
    responses = [p["generated_preview"] for r in rows for k,p in r["policies"].items()
                 if policies is None or k in policies]
    return dict(total=len(responses), at_cap=sum(len(x) == 100 for x in responses))


def summarize(manifest):
    runs = load_runs()
    rows = [r for rs in runs.values() for r in rs]
    ids = [r["doc_id"] for r in rows]
    contexts = manifest["source"]["context_sha256"]
    first = {}
    for k in sorted(contexts):
        first.setdefault(contexts[k], k)
    schemes = {"prompt_id": ids, "source_context": [first[contexts[k]] for k in ids],
               "base_index": [re.sub(r"_\d+tok_", "_", k) for k in ids]}
    require(set(ids) == set(contexts) and Counter(Counter(ids).values()) == {2:130, 4:50}, "Cluster composition")
    require([len(set(keys)) for keys in schemes.values()] == [180, 179, 100], "Cluster counts")
    lb = [r for r in rows if r["doc_id"].startswith("longbench_")]
    caps = {k:preview_counts(lb,[k]) for k in sorted({p for r in lb for p in r["policies"]})}
    policies = sorted(set.intersection(*(set(x["policies"]) for x in rows)))
    ratio = {k:np.array([r["policies"][k]["physical_persistent_bytes"] /
                         r["policies"]["full_kv"]["physical_persistent_bytes"] for r in rows]) for k in policies}
    require(max(ratio[AOD].max(), ratio[CURRENT].max()) <= 0.25, "Online cap exceeded")
    overview = {}
    for k in policies:
        kl = np.array([r["policies"][k]["next_token_kl"] for r in rows])
        outcomes = Counter((int(r["policies"]["full_kv"]["em"]), int(r["policies"][k]["em"])) for r in rows)
        overview[k] = dict(kl_mean=float(kl.mean()), storage_pct=float(100*ratio[k].mean()),
            max_storage_pct=float(100*ratio[k].max()), over_quarter=int((ratio[k] > .25).sum()),
            cc_ci_ic_ii=[outcomes[pair] for pair in ((1,1),(1,0),(0,1),(0,0))])
    comparisons = {}
    for a in (AOD, OFFLINE, "alloc_cast_contrib_weighted", "alloc_cast_offline_cached"):
        comparisons[a] = dict(
            relative_delta_pct=100*(overview[a]["kl_mean"]/overview[CURRENT]["kl_mean"]-1),
            pooled={k:clustered(rows,a,CURRENT,v) for k,v in schemes.items()},
            by_model={})
        for model in MODELS:
            rs = [r for k,items in runs.items() if k.startswith(model) for r in items]
            comparisons[a]["by_model"][model] = clustered(rs,a,CURRENT,[r["doc_id"] for r in rs])
    floor = {}
    for m in MODELS:
        low = json.loads((ROOT/f"output/pass3/p5_quality_{m}_4096_b20.json").read_text())["per_prompt"]
        b = [r["policies"][AOD]["physical_persistent_bytes"] /
             r["policies"]["full_kv"]["physical_persistent_bytes"] for r in low]
        floor[m] = dict(n=len(low), above_requested=sum(v>.2 for v in b), min_ratio=min(b), max_ratio=max(b),
                        max_abs_kl_difference=float(abs(diff(low)).max()))
    return dict(bootstrap_draws=NBOOT, seed=SEED, storage_floor_20pct=floor,
        duplicate_context_items={k:first[h] for k,h in contexts.items() if k != first[h]},
        approximate_preview_scores=manifest["source"]["approximate_preview_scores"], manifest_files=Counter(x["group"] for x in manifest["files"]),
        primary_n=len(rows), cluster_counts={k:len(set(v)) for k,v in schemes.items()},
        identical_storage_bytes=int((ratio[AOD]==ratio[CURRENT]).sum()),
        max_abs_storage_gap_pp=float(100*np.max(np.abs(ratio[AOD]-ratio[CURRENT]))),
        means_and_transitions=overview, vs_current_online=comparisons,
        preview_cap_longbench=dict(all=preview_counts(lb), scored_eight=preview_counts(lb,SCORED), by_policy=caps),
        missing_literal_answer=Counter(x["category"] for x in rows if not x["prompt_guards"]["answer_in_context"]),
        as_many_tokens_4k_8k={m:sum(x["doc_id"] == y["doc_id"] and x["seq_len"] == y["seq_len"]
            for x,y in zip(runs[m+"_4k"][:50],runs[m+"_8k"][:50])) for m in MODELS},
        per_cell=per_cell(runs))


def compare_prior(result, prior):
    for run, scores in result["approximate_preview_scores"].items():
        old_scores = prior["task_level_longbench_vs_ruler_breakdown"][run]["longbench_all"]
        for key, score in scores.items():
            require(score == old_scores[key]["official_longbench_score_mean"], f"Preview score mismatch {run}/{key}")
    # Independently check all 72 contrasts against the preceding machine-readable analysis.
    for run, rows in result["per_cell"].items():
        old = prior["per_run_12test_and_global_72test_stats"][run]
        for r, item in zip(rows, old, strict=True):
            require(item["comparison"] == f"{r['a']} - {r['b']}", "Comparison ID mismatch")
            np.testing.assert_allclose(r["ci95"], item["boot_ci95_obs"], rtol=0, atol=5.01e-7)
            for test in ("wilcoxon", "sign"):
                np.testing.assert_allclose(r[test], item["p_"+test], rtol=1e-10, atol=0)
                for n, prefix in ((12, "holm_within_run_12_"), (72, "holm_global_72_")):
                    np.testing.assert_allclose(r[f"{test}_holm_{n}"], item[prefix+test]["holm_p_adj"], rtol=1e-10, atol=0)
    for item in prior["primary_online_6cell_gate_a"]:
        row = result["per_cell"][item["run"]][0]
        for test in ("wilcoxon","sign"):
            np.testing.assert_allclose(row[test+"_holm_6"],item["holm_6cell_"+test]["holm_p_adj"],rtol=1e-10,atol=0)
    for a, comparison in result["vs_current_online"].items():
        check = prior["pooled_and_clustered_comparisons"][a+" - "+CURRENT]["cluster_aware"]
        primary = comparison["pooled"]["prompt_id"]
        np.testing.assert_allclose(primary["weighted_ci95"],check["cluster_weighted_boot_ci95"],rtol=0,atol=5.01e-7)
        np.testing.assert_allclose(primary["cluster_tests"]["wilcoxon"],check["cluster_p_wilcoxon"],rtol=1e-10,atol=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--create-manifest", action="store_true")
    p.add_argument("--longbench-zip", type=Path)
    p.add_argument("--compare-prior", action="store_true")
    args = p.parse_args()
    if args.create_manifest:
        require(args.longbench_zip, "Manifest generation requires the pinned LongBench archive")
        create_manifest(args.longbench_zip)
    manifest = verify_manifest(args.longbench_zip)
    result = summarize(manifest)
    if args.compare_prior:
        compare_prior(result, json.loads((ROOT/"output/pass3/pub1_comprehensive_audit.json").read_text()))
        print("Prior checks passed for all 72 contrast intervals, rank/sign tests and Holm families.")
    save(OUT/"evidence.json", result)
    print(f"Verified {len(manifest['files'])} archive files. Source ZIP rechecked: {bool(args.longbench_zip)}.")
    print(json.dumps(result["vs_current_online"][AOD]["pooled"], indent=2))


if __name__ == "__main__":
    main()
