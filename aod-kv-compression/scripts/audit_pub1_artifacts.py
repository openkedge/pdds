#!/usr/bin/env python3
"""Publication Pass 1 — Comprehensive Raw-Artifact, Statistical, Task-Level, and Systems Audit.

Reads ONLY frozen Pass 1/2/3 machine-readable JSON artifacts (and cached THUDM/LongBench
data.zip for official multi-answer LongBench scoring) and produces:
  output/pass3/pub1_comprehensive_audit.json

Does NOT silently modify or overwrite any Pass 3 raw artifact.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from difflib import SequenceMatcher
import json
import math
from pathlib import Path
import re
import string
import zipfile
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
P3_DIR = ROOT / "output/pass3"
P2_DIR = ROOT / "output/pass2"

RUNS_25 = [
    ("qwen7b_4k",   "Qwen2.5-7B-Instruct",  "4K",  "p5_quality_qwen7b_4096_b25.json"),
    ("qwen7b_8k",   "Qwen2.5-7B-Instruct",  "8K",  "p5_quality_qwen7b_8192_b25.json"),
    ("qwen7b_32k",  "Qwen2.5-7B-Instruct",  "32K", "p5_quality_qwen7b_32768_b25.json"),
    ("llama8b_4k",  "Llama-3.1-8B-Instruct","4K",  "p5_quality_llama8b_4096_b25.json"),
    ("llama8b_8k",  "Llama-3.1-8B-Instruct","8K",  "p5_quality_llama8b_8192_b25.json"),
    ("llama8b_32k", "Llama-3.1-8B-Instruct","32K", "p5_quality_llama8b_32768_b25.json"),
]

RUNS_20 = [
    ("qwen7b_4k_b20",  "Qwen2.5-7B-Instruct",   "4K", "p5_quality_qwen7b_4096_b20.json"),
    ("llama8b_4k_b20", "Llama-3.1-8B-Instruct", "4K", "p5_quality_llama8b_4096_b20.json"),
]


# =============================================================================
# Exact unrounded statistical helpers (NO literal p = 0 rounding!)
# =============================================================================

def exact_sign_test_p(diffs: np.ndarray) -> tuple[float, str, int, int, int]:
    """Exact two-sided binomial sign test without underflow to literal 0.

    Returns (p_float, p_str_sci, n_wins_neg, n_ties, n_losses_pos) where
    negative diff means A < B (win for A when lower is better).
    """
    neg = int(np.sum(diffs < -1e-12))
    pos = int(np.sum(diffs > 1e-12))
    ties = int(diffs.size - neg - pos)
    n_nz = neg + pos
    if n_nz == 0:
        return 1.0, "1.00e+00", neg, ties, pos
    k = min(neg, pos)
    # Exact log-space computation so arbitrarily small p-values stay representable
    # P = 2 * sum_{i=0}^k C(n_nz, i) * 2^{-n_nz}
    log_terms = [
        math.lgamma(n_nz + 1) - math.lgamma(i + 1) - math.lgamma(n_nz - i + 1) - n_nz * math.log(2.0)
        for i in range(k + 1)
    ]
    m = max(log_terms)
    log_tail = m + math.log(sum(math.exp(lt - m) for lt in log_terms))
    log_p = min(0.0, math.log(2.0) + log_tail)
    p_val = math.exp(log_p) if log_p > -700 else 0.0
    if p_val > 0.0:
        p_str = f"{p_val:.3e}"
    else:
        log10_p = log_p / math.log(10.0)
        exp10 = int(math.floor(log10_p))
        mant = 10.0 ** (log10_p - exp10)
        p_str = f"{mant:.2f}e{exp10:+d}"
    return float(p_val), p_str, neg, ties, pos


def wilcoxon_exact_or_asymp(diffs: np.ndarray) -> tuple[float, str, str]:
    """Two-sided Wilcoxon signed-rank test on nonzero paired differences."""
    nz = diffs[np.abs(diffs) > 1e-12]
    if nz.size == 0:
        return 1.0, "1.00e+00", "all_zero"
    if nz.size <= 50:
        res = stats.wilcoxon(nz, alternative="two-sided", method="exact")
        method = "exact"
    else:
        res = stats.wilcoxon(nz, alternative="two-sided", method="approx")
        method = "approx"
    p = float(res.pvalue)
    # Guard against underflow to 0.0 via normal z-approximation log-sf if p == 0
    if p == 0.0:
        # Compute z from ranks directly
        ranks = stats.rankdata(np.abs(nz))
        w_plus = float(np.sum(ranks[nz > 0]))
        n = nz.size
        mu = n * (n + 1) / 4.0
        # tie correction
        _, counts = np.unique(np.abs(nz), return_counts=True)
        tie_term = float(np.sum(counts * (counts * counts - 1)))
        var = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_term) / 24.0
        z = abs(w_plus - mu) / math.sqrt(max(var, 1e-12))
        log_p = math.log(2.0) + float(stats.norm.logsf(z))
        log10_p = log_p / math.log(10.0)
        exp10 = int(math.floor(log10_p))
        mant = 10.0 ** (log10_p - exp10)
        return float(math.exp(max(log_p, -700.0))), f"{mant:.2f}e{exp10:+d}", "approx_logsf"
    return p, f"{p:.3e}", method


def paired_t_exact(diffs: np.ndarray) -> tuple[float, float, str]:
    n = diffs.size
    if n < 2:
        return 0.0, 1.0, "1.00e+00"
    sd = float(np.std(diffs, ddof=1))
    if sd <= 1e-15:
        return (0.0, 1.0, "1.00e+00") if abs(float(np.mean(diffs))) <= 1e-15 else (float("inf"), 0.0, "<1e-300")
    t_stat = float(np.mean(diffs) / (sd / math.sqrt(n)))
    p = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    if p == 0.0:
        log_p = math.log(2.0) + float(stats.t.logsf(abs(t_stat), df=n - 1))
        log10_p = log_p / math.log(10.0)
        exp10 = int(math.floor(log10_p))
        mant = 10.0 ** (log10_p - exp10)
        return t_stat, 0.0, f"{mant:.2f}e{exp10:+d}"
    return t_stat, p, f"{p:.3e}"


def paired_full_stats(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    *,
    seed: int = 20261213,
    n_boot: int = 10000,
    cluster_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Full publication statistical profile for paired (A - B) where lower is better."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diffs = a - b
    n = int(diffs.size)
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    med_a = float(np.median(a))
    med_b = float(np.median(b))
    mean_d = float(np.mean(diffs))
    med_d = float(np.median(diffs))
    rel_mean_pct = 100.0 * mean_d / max(abs(mean_b), 1e-12)
    rel_med_pct = 100.0 * (med_a - med_b) / max(abs(med_b), 1e-12)

    # 5% trimmed mean & Winsorized mean (outlier robustness)
    trim5_d = float(stats.trim_mean(diffs, 0.05))
    lo_w, hi_w = np.percentile(diffs, [5.0, 95.0])
    wins5_d = float(np.mean(np.clip(diffs, lo_w, hi_w)))
    # Paired Cohen's dz
    sd_d = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    cohens_dz = float(mean_d / sd_d) if sd_d > 1e-15 else 0.0

    # Prompt-level paired bootstrap CI
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_means = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(b_means, 2.5)), float(np.percentile(b_means, 97.5))

    p_sign, p_sign_str, wins, ties, losses = exact_sign_test_p(diffs)
    p_wilcox, p_wilcox_str, w_method = wilcoxon_exact_or_asymp(diffs)
    t_stat, p_t, p_t_str = paired_t_exact(diffs)

    out: dict[str, Any] = {
        "n_obs": n,
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "median_a": round(med_a, 6),
        "median_b": round(med_b, 6),
        "abs_diff_mean": round(mean_d, 6),
        "abs_diff_median": round(med_d, 6),
        "abs_diff_trim5": round(trim5_d, 6),
        "abs_diff_winsor5": round(wins5_d, 6),
        "rel_mean_pct": round(rel_mean_pct, 2),
        "rel_median_pct": round(rel_med_pct, 2),
        "cohens_dz": round(cohens_dz, 4),
        "wins_ties_losses": {"wins_a": wins, "ties": ties, "losses_a": losses},
        "boot_ci95_obs": [round(ci_lo, 6), round(ci_hi, 6)],
        "t_stat": round(t_stat, 4),
        "p_t": p_t,
        "p_t_str": p_t_str,
        "p_wilcoxon": p_wilcox,
        "p_wilcoxon_str": p_wilcox_str,
        "wilcoxon_method": w_method,
        "p_sign": p_sign,
        "p_sign_str": p_sign_str,
    }

    if cluster_ids is not None:
        # Cluster-aware bootstrap AND cluster-averaged paired tests!
        cl_map: dict[str, list[int]] = defaultdict(list)
        for i, cid in enumerate(cluster_ids):
            cl_map[cid].append(i)
        c_keys = sorted(cl_map.keys())
        n_cl = len(c_keys)
        # Cluster-level observation sums & counts for exact weighted cluster bootstrap (preserving total-mean estimand)
        cl_sums = np.array([float(np.sum(diffs[cl_map[k]])) for k in c_keys], dtype=np.float64)
        cl_cnts = np.array([float(len(cl_map[k])) for k in c_keys], dtype=np.float64)
        cl_means = cl_sums / cl_cnts

        # Cluster bootstrap of the observation-weighted pooled mean
        c_idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
        c_boot_weighted = cl_sums[c_idx].sum(axis=1) / cl_cnts[c_idx].sum(axis=1)
        c_boot_unweighted = cl_means[c_idx].mean(axis=1)

        cp_sign, cp_sign_str, c_w, c_t, c_l = exact_sign_test_p(cl_means)
        cp_wil, cp_wil_str, cw_m = wilcoxon_exact_or_asymp(cl_means)
        ct_stat, cp_t, cp_t_str = paired_t_exact(cl_means)

        out["cluster_aware"] = {
            "n_clusters": n_cl,
            "cluster_weighted_boot_ci95": [round(float(np.percentile(c_boot_weighted, 2.5)), 6),
                                           round(float(np.percentile(c_boot_weighted, 97.5)), 6)],
            "cluster_equal_weight_mean": round(float(np.mean(cl_means)), 6),
            "cluster_equal_weight_boot_ci95": [round(float(np.percentile(c_boot_unweighted, 2.5)), 6),
                                               round(float(np.percentile(c_boot_unweighted, 97.5)), 6)],
            "cluster_wins_ties_losses": {"wins_a": c_w, "ties": c_t, "losses_a": c_l},
            "cluster_p_t_str": cp_t_str,
            "cluster_p_wilcoxon_str": cp_wil_str,
            "cluster_p_sign_str": cp_sign_str,
            "cluster_p_wilcoxon": cp_wil,
            "cluster_p_sign": cp_sign,
        }
    return out


def holm_adjust_unrounded(p_vals: list[float], p_strs: list[str]) -> list[dict[str, Any]]:
    """Exact Holm-Bonferroni adjustment WITHOUT pre-rounding p-values to 0."""
    m = len(p_vals)
    # Sort using exact float; if float == 0.0, sort by parsed scientific notation exponent
    def _parse_log10(pf: float, ps: str) -> float:
        if pf > 0.0:
            return math.log10(pf)
        if "e" in ps.lower():
            parts = ps.lower().replace("<", "").split("e")
            return math.log10(max(float(parts[0]), 1e-12)) + float(parts[1])
        return -999.0

    log10s = [_parse_log10(pf, ps) for pf, ps in zip(p_vals, p_strs)]
    order = sorted(range(m), key=lambda i: log10s[i])
    out = [None] * m
    running_log10 = -1e9
    for rank, idx in enumerate(order):
        mult = m - rank
        adj_log10 = min(0.0, log10s[idx] + math.log10(mult))
        running_log10 = max(running_log10, adj_log10)
        if running_log10 > -300.0:
            adj_f = 10.0 ** running_log10
            adj_s = f"{adj_f:.3e}" if adj_f < 1e-3 else f"{adj_f:.6f}"
        else:
            exp10 = int(math.floor(running_log10))
            mant = 10.0 ** (running_log10 - exp10)
            adj_f = 0.0
            adj_s = f"{mant:.2f}e{exp10:+d}"
        out[idx] = {
            "rank": rank + 1,
            "multiplier": mult,
            "holm_p_adj": adj_f,
            "holm_p_adj_str": adj_s,
            "survives_005": bool(running_log10 < math.log10(0.05)),
        }
    return out  # type: ignore[return-value]


# =============================================================================
# Official LongBench Scoring Helpers (from THUDM/LongBench metrics.py)
# =============================================================================

def _lb_normalize_answer(s: str) -> str:
    """Official SQuAD / LongBench QA English normalization."""
    s = s.lower()
    exclude = set(string.punctuation)
    s = "".join(ch for ch in s if ch not in exclude)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def lb_qa_f1_score(prediction: str, ground_truth: str) -> float:
    pred_toks = _lb_normalize_answer(prediction).split()
    gt_toks = _lb_normalize_answer(ground_truth).split()
    common = Counter(pred_toks) & Counter(gt_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gt_toks)
    return 2.0 * precision * recall / (precision + recall)


def lb_code_sim_score(prediction: str, ground_truth: str) -> float:
    """Official LongBench LCC code similarity (first non-empty non-comment line ratio)."""
    all_lines = prediction.lstrip("\n").split("\n")
    pred_line = ""
    for line in all_lines:
        if ("`" not in line) and ("#" not in line) and ("//" not in line) and line.strip():
            pred_line = line
            break
    if not pred_line and all_lines:
        pred_line = all_lines[0]
    return float(SequenceMatcher(None, pred_line, ground_truth).ratio())


def load_official_longbench_answers() -> dict[str, list[str]]:
    """Read ALL official reference answers from cached THUDM/LongBench data.zip."""
    zpath = ROOT / "cast-3/hf/hub/datasets--THUDM--LongBench/snapshots/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/data.zip"
    if not zpath.exists():
        return {}
    ans_map: dict[str, list[str]] = {}
    with zipfile.ZipFile(zpath, "r") as zf:
        for sub in ("hotpotqa", "qasper", "multifieldqa_en", "lcc"):
            member = f"data/{sub}.jsonl"
            if member not in zf.namelist():
                continue
            with zf.open(member) as fh:
                for row_i, raw_line in enumerate(fh):
                    if row_i >= 20:
                        break
                    row = json.loads(raw_line.decode("utf-8"))
                    ans_list = row.get("answers", [])
                    if not isinstance(ans_list, list):
                        ans_list = [str(ans_list)]
                    ans_map[f"longbench_{sub}_{row_i:03d}"] = [str(x) for x in ans_list]
    return ans_map


def mcnemar_exact(b_c2i: int, c_i2c: int) -> dict[str, Any]:
    """Exact two-sided McNemar test on discordant binary task transitions."""
    n = b_c2i + c_i2c
    if n == 0:
        return {"discordant": 0, "c_to_i": 0, "i_to_c": 0, "p_mcnemar_exact": 1.0}
    k = min(b_c2i, c_i2c)
    p = float(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)))
    return {"discordant": n, "c_to_i": b_c2i, "i_to_c": c_i2c, "p_mcnemar_exact": round(p, 6)}


# =============================================================================
# Main Audit Routine
# =============================================================================

def main() -> None:
    data_25 = {r: json.loads((P3_DIR / fn).read_text()) for r, _, _, fn in RUNS_25}
    data_20 = {r: json.loads((P3_DIR / fn).read_text()) for r, _, _, fn in RUNS_20}
    lb_official_answers = load_official_longbench_answers()

    # -------------------------------------------------------------------------
    # 1. Table 4 Complete Unambiguous Reconciliation & Pooled Reproducibility
    # -------------------------------------------------------------------------
    core_policies = [
        "full_kv", "uniform_2bit", "uniform_k4v2", "uniform_4bit", "uniform_4bit_prot",
        "kvtuner_layerwise", "ratequant_waterfilling",
        "alloc_current_output_error", "alloc_cast_dH_256", "alloc_cast_contrib_weighted",
        "alloc_cast_offline_cached", "alloc_cast_offline_plus_online_prot",
    ]
    factorial_policies = ["fact_out_prot_out_err", "fact_cast_full_safecal", "fact_cast_no_depth_w"]

    reconciliation_rows = []
    max_summary_repro_err = 0.0
    pooled_obs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pooled_cluster_180: list[str] = []
    pooled_cluster_100: list[str] = []
    pooled_model: list[str] = []
    pooled_ctx: list[str] = []
    pooled_source: list[str] = []

    for rkey, model, ctx, fn in RUNS_25:
        d = data_25[rkey]
        pp = d["per_prompt"]
        full_ok = [p["policies"]["full_kv"]["em"] >= 0.5 for p in pp]
        n_full_ok = sum(full_ok)

        for p in pp:
            did = p["doc_id"]
            pooled_cluster_180.append(did)
            if did.startswith("longbench_"):
                pooled_cluster_100.append(did)
            else:
                parts = did.split("_")
                pooled_cluster_100.append("_".join(x for x in parts if not x.endswith("tok")))
            pooled_model.append(model)
            pooled_ctx.append(ctx)
            pooled_source.append("longbench" if p["benchmark"].startswith("longbench") else "ruler")

        all_pols_here = [pol for pol in core_policies + factorial_policies if pol in d["policy_summary"]]
        for pol in all_pols_here:
            recs = [p["policies"][pol] for p in pp]
            kls = np.array([r["next_token_kl"] for r in recs], dtype=np.float64)
            ppls = np.array([r["perplexity"] for r in recs], dtype=np.float64)
            bs = np.array([r["physical_byte_ratio"] for r in recs], dtype=np.float64)
            ems = np.array([r["em"] for r in recs], dtype=np.float64)
            f1s = np.array([r["f1"] for r in recs], dtype=np.float64)
            tfs = np.array([r["tf_greedy_agree"] for r in recs], dtype=np.float64)
            fdivs = np.array([r["first_token_divergence"] for r in recs], dtype=np.float64)
            comps = np.array([r["total_compression_ms"] for r in recs], dtype=np.float64)
            tpots = np.array([r["tpot_ms_mean"] for r in recs], dtype=np.float64)

            # Check exact reproduction against policy_summary
            rep_kl = float(d["policy_summary"][pol]["next_token_kl_mean"])
            max_summary_repro_err = max(max_summary_repro_err, abs(float(np.mean(kls)) - rep_kl))

            # Transitions vs full_kv EM
            c2c = int(sum(1 for r, ok in zip(recs, full_ok) if ok and r["em"] >= 0.5))
            c2i = int(sum(1 for r, ok in zip(recs, full_ok) if ok and r["em"] < 0.5))
            i2c = int(sum(1 for r, ok in zip(recs, full_ok) if (not ok) and r["em"] >= 0.5))
            i2i = int(sum(1 for r, ok in zip(recs, full_ok) if (not ok) and r["em"] < 0.5))
            pres = c2c / max(n_full_ok, 1)

            reconciliation_rows.append({
                "run": rkey,
                "model": model,
                "context": ctx,
                "target_budget": 0.25,
                "n_prompts": len(pp),
                "policy": pol,
                "phys_byte_ratio_mean": round(float(np.mean(bs)), 4),
                "phys_byte_ratio_max": round(float(np.max(bs)), 4),
                "kl_mean": round(float(np.mean(kls)), 6),
                "kl_median": round(float(np.median(kls)), 6),
                "kl_std": round(float(np.std(kls, ddof=1)), 6),
                "ppl_mean": round(float(np.mean(ppls)), 4),
                "tf_agree_mean": round(float(np.mean(tfs)), 4),
                "first_div_mean": round(float(np.mean(fdivs)), 2),
                "em_mean": round(float(np.mean(ems)), 4),
                "f1_mean": round(float(np.mean(f1s)), 4),
                "full_kv_preservation": round(pres, 4),
                "transitions": {"c_to_c": c2c, "c_to_i": c2i, "i_to_c": i2c, "i_to_i": i2i,
                                "mcnemar": mcnemar_exact(c2i, i2c)},
                "comp_ms_mean": round(float(np.mean(comps)), 2),
                "tpot_ms_mean": round(float(np.mean(tpots)), 3),
            })
            if pol in core_policies:
                for p in pp:
                    pooled_obs[pol].append(p["policies"][pol])

    # Add 20% B rows explicitly
    rows_b20 = []
    for rkey, model, ctx, fn in RUNS_20:
        d = data_20[rkey]
        pp = d["per_prompt"]
        for pol in core_policies:
            if pol not in d["policy_summary"]:
                continue
            s = d["policy_summary"][pol]
            rows_b20.append({
                "run": rkey, "model": model, "context": ctx, "target_budget": 0.20,
                "n_prompts": len(pp), "policy": pol,
                "phys_byte_ratio_mean": s["physical_byte_ratio_mean"],
                "kl_mean": s["next_token_kl_mean"],
                "ppl_mean": s["ppl_mean"],
                "em_mean": s["em_mean"],
                "f1_mean": s["f1_mean"],
                "full_kv_preservation": s["full_kv_correct_preservation"],
            })

    # Verify pooled means across all 460 observations for every core policy
    pooled_summary = {}
    full_ok_all = [r["em"] >= 0.5 for r in pooled_obs["full_kv"]]
    n_full_ok_all = sum(full_ok_all)
    for pol in core_policies:
        recs = pooled_obs[pol]
        c2c = int(sum(1 for r, ok in zip(recs, full_ok_all) if ok and r["em"] >= 0.5))
        c2i = int(sum(1 for r, ok in zip(recs, full_ok_all) if ok and r["em"] < 0.5))
        i2c = int(sum(1 for r, ok in zip(recs, full_ok_all) if (not ok) and r["em"] >= 0.5))
        i2i = int(sum(1 for r, ok in zip(recs, full_ok_all) if (not ok) and r["em"] < 0.5))
        pooled_summary[pol] = {
            "n_obs": len(recs),
            "phys_byte_ratio_mean": round(float(np.mean([r["physical_byte_ratio"] for r in recs])), 4),
            "kl_mean": round(float(np.mean([r["next_token_kl"] for r in recs])), 6),
            "kl_median": round(float(np.median([r["next_token_kl"] for r in recs])), 6),
            "ppl_mean": round(float(np.mean([r["perplexity"] for r in recs])), 4),
            "tf_agree_mean": round(float(np.mean([r["tf_greedy_agree"] for r in recs])), 4),
            "em_mean": round(float(np.mean([r["em"] for r in recs])), 4),
            "f1_mean": round(float(np.mean([r["f1"] for r in recs])), 4),
            "full_kv_preservation": round(c2c / max(n_full_ok_all, 1), 4),
            "transitions": {"c_to_c": c2c, "c_to_i": c2i, "i_to_c": i2c, "i_to_i": i2i,
                            "mcnemar": mcnemar_exact(c2i, i2c)},
        }

    # -------------------------------------------------------------------------
    # 2. Task 5 — Complete Paired Statistical Audit (Per-Run + Pooled + Clustered)
    # -------------------------------------------------------------------------
    # Family 1: Per-run 12-test Gate A & B family (identical structure to Pass 3 P5,
    #           recomputed with EXACT unrounded sign-test and Wilcoxon Holm adjustment!)
    per_run_stats: dict[str, list[dict[str, Any]]] = {}
    all_72_sign_p, all_72_sign_s = [], []
    all_72_wil_p, all_72_wil_s = [], []
    all_72_refs = []

    cands_gate = ("alloc_cast_dH_256", "alloc_cast_contrib_weighted", "alloc_cast_offline_plus_online_prot")
    refs_gate = ("alloc_current_output_error", "uniform_k4v2", "kvtuner_layerwise", "ratequant_waterfilling")

    for rkey, model, ctx, _ in RUNS_25:
        pp = data_25[rkey]["per_prompt"]
        rows_r = []
        p_signs, s_signs, p_wils, s_wils = [], [], [], []
        for cand in cands_gate:
            for ref in refs_gate:
                va = np.array([p["policies"][cand]["next_token_kl"] for p in pp], dtype=np.float64)
                vb = np.array([p["policies"][ref]["next_token_kl"] for p in pp], dtype=np.float64)
                st = paired_full_stats(va, vb, seed=20261213)
                st["run"] = rkey
                st["comparison"] = f"{cand} - {ref}"
                rows_r.append(st)
                p_signs.append(st["p_sign"])
                s_signs.append(st["p_sign_str"])
                p_wils.append(st["p_wilcoxon"])
                s_wils.append(st["p_wilcoxon_str"])
                all_72_sign_p.append(st["p_sign"])
                all_72_sign_s.append(st["p_sign_str"])
                all_72_wil_p.append(st["p_wilcoxon"])
                all_72_wil_s.append(st["p_wilcoxon_str"])
                all_72_refs.append((rkey, len(rows_r) - 1))
        h_sign = holm_adjust_unrounded(p_signs, s_signs)
        h_wil = holm_adjust_unrounded(p_wils, s_wils)
        for i, row in enumerate(rows_r):
            row["holm_within_run_12_sign"] = h_sign[i]
            row["holm_within_run_12_wilcoxon"] = h_wil[i]
        per_run_stats[rkey] = rows_r

    # Global 72-test Holm-Bonferroni adjustment across ALL 6 runs x 12 tests
    h72_sign = holm_adjust_unrounded(all_72_sign_p, all_72_sign_s)
    h72_wil = holm_adjust_unrounded(all_72_wil_p, all_72_wil_s)
    for gi, (rkey, idx_r) in enumerate(all_72_refs):
        per_run_stats[rkey][idx_r]["holm_global_72_sign"] = h72_sign[gi]
        per_run_stats[rkey][idx_r]["holm_global_72_wilcoxon"] = h72_wil[gi]

    # Primary 6-cell Gate A family: ONLY online alloc_cast_dH_256 vs alloc_current_output_error
    gate_a_6_p_w, gate_a_6_s_w, gate_a_6_p_s, gate_a_6_s_s = [], [], [], []
    gate_a_6_rows = []
    for rkey, *_ in RUNS_25:
        r0 = next(x for x in per_run_stats[rkey] if x["comparison"] == "alloc_cast_dH_256 - alloc_current_output_error")
        gate_a_6_rows.append(r0)
        gate_a_6_p_w.append(r0["p_wilcoxon"])
        gate_a_6_s_w.append(r0["p_wilcoxon_str"])
        gate_a_6_p_s.append(r0["p_sign"])
        gate_a_6_s_s.append(r0["p_sign_str"])
    h6_w = holm_adjust_unrounded(gate_a_6_p_w, gate_a_6_s_w)
    h6_s = holm_adjust_unrounded(gate_a_6_p_s, gate_a_6_s_s)
    primary_online_6cell = []
    for i, r0 in enumerate(gate_a_6_rows):
        primary_online_6cell.append({
            "run": r0["run"],
            "n_obs": r0["n_obs"],
            "mean_dH": r0["mean_a"],
            "mean_out_err": r0["mean_b"],
            "abs_diff_mean": r0["abs_diff_mean"],
            "abs_diff_median": r0["abs_diff_median"],
            "rel_mean_pct": r0["rel_mean_pct"],
            "wins_ties_losses": r0["wins_ties_losses"],
            "boot_ci95_obs": r0["boot_ci95_obs"],
            "p_t_str": r0["p_t_str"],
            "p_wilcoxon_str": r0["p_wilcoxon_str"],
            "p_sign_str": r0["p_sign_str"],
            "holm_6cell_wilcoxon": h6_w[i],
            "holm_6cell_sign": h6_s[i],
        })

    # Pooled statistical tests WITH cluster-aware resampling (180 unique docs & 100 base clusters!)
    pooled_comparisons = {}
    for cand, ref in [
        ("alloc_cast_dH_256", "alloc_current_output_error"),
        ("alloc_cast_offline_plus_online_prot", "alloc_current_output_error"),
        ("alloc_cast_offline_plus_online_prot", "alloc_cast_dH_256"),
        ("alloc_cast_contrib_weighted", "alloc_current_output_error"),
        ("alloc_cast_offline_cached", "alloc_current_output_error"),
        ("alloc_cast_dH_256", "uniform_k4v2"),
        ("alloc_cast_offline_plus_online_prot", "uniform_k4v2"),
        ("alloc_cast_dH_256", "ratequant_waterfilling"),
        ("alloc_cast_dH_256", "kvtuner_layerwise"),
        ("uniform_4bit_prot", "uniform_4bit"),
    ]:
        va = np.array([r["next_token_kl"] for r in pooled_obs[cand]], dtype=np.float64)
        vb = np.array([r["next_token_kl"] for r in pooled_obs[ref]], dtype=np.float64)
        st180 = paired_full_stats(va, vb, seed=20261213, cluster_ids=pooled_cluster_180)
        st100 = paired_full_stats(va, vb, seed=20261213, cluster_ids=pooled_cluster_100)
        st180["cluster_aware_100_base"] = st100["cluster_aware"]

        # Per-model pooled (with 180-doc cluster awareness within each model: 180 unique docs per model!)
        per_model = {}
        for mname in ("Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"):
            mask = [i for i, m in enumerate(pooled_model) if m == mname]
            per_model[mname] = paired_full_stats(
                va[mask], vb[mask], seed=20261213,
                cluster_ids=[pooled_cluster_180[i] for i in mask],
            )
        # Per-source pooled (LongBench vs RULER)
        per_source = {}
        for sname in ("longbench", "ruler"):
            mask = [i for i, s in enumerate(pooled_source) if s == sname]
            per_source[sname] = paired_full_stats(
                va[mask], vb[mask], seed=20261213,
                cluster_ids=[pooled_cluster_180[i] for i in mask],
            )
        st180["by_model"] = per_model
        st180["by_source"] = per_source
        pooled_comparisons[f"{cand} - {ref}"] = st180

    # Factorial comparisons on 4K (Qwen & Llama)
    factorial_audit = {}
    for rkey in ("qwen7b_4k", "llama8b_4k"):
        pp = data_25[rkey]["per_prompt"]
        factorial_audit[rkey] = {}
        for label, ca, cb in [
            ("residual_prot_4bit", "uniform_4bit_prot", "uniform_4bit"),
            ("prot_scorer_swap_cast_vs_outerr", "alloc_current_output_error", "fact_out_prot_out_err"),
            ("depth_weights_thm3_vs_flat", "alloc_cast_dH_256", "fact_cast_no_depth_w"),
            ("safe_calibration_thm2b_vs_none", "fact_cast_full_safecal", "alloc_cast_dH_256"),
            ("online_cast_dH_vs_outerr", "alloc_cast_dH_256", "alloc_current_output_error"),
            ("off_plus_on_cast_vs_outerr", "alloc_cast_offline_plus_online_prot", "alloc_current_output_error"),
            ("off_plus_on_cast_vs_online_dH", "alloc_cast_offline_plus_online_prot", "alloc_cast_dH_256"),
        ]:
            va = np.array([p["policies"][ca]["next_token_kl"] for p in pp], dtype=np.float64)
            vb = np.array([p["policies"][cb]["next_token_kl"] for p in pp], dtype=np.float64)
            factorial_audit[rkey][label] = paired_full_stats(va, vb, seed=20261213)

    # Byte-offset & length-matched LongBench audit for offline_plus_online_prot!
    off_on_byte_audit = {}
    for rkey in ("qwen7b_4k", "qwen7b_8k", "llama8b_4k", "llama8b_8k"):
        pp = data_25[rkey]["per_prompt"]
        max_l = data_25[rkey]["max_length"]
        lb_full = [p for p in pp if p["benchmark"].startswith("longbench") and p["seq_len"] >= max_l - 20]
        lb_short = [p for p in pp if p["benchmark"].startswith("longbench") and p["seq_len"] < max_l - 20]
        ru = [p for p in pp if p["benchmark"] == "ruler_protocol"]
        sub_res = {}
        for sname, sub in [("lb_full_len", lb_full), ("lb_short_len", lb_short), ("ruler_full_len", ru)]:
            if not sub:
                continue
            oe = np.array([p["policies"]["alloc_current_output_error"]["next_token_kl"] for p in sub])
            dh = np.array([p["policies"]["alloc_cast_dH_256"]["next_token_kl"] for p in sub])
            oo = np.array([p["policies"]["alloc_cast_offline_plus_online_prot"]["next_token_kl"] for p in sub])
            b_oo = np.array([p["policies"]["alloc_cast_offline_plus_online_prot"]["physical_byte_ratio"] for p in sub])
            b_dh = np.array([p["policies"]["alloc_cast_dH_256"]["physical_byte_ratio"] for p in sub])
            sub_res[sname] = {
                "n": len(sub),
                "mean_b_online": round(float(b_dh.mean()), 4),
                "mean_b_off_on": round(float(b_oo.mean()), 4),
                "kl_out_err": round(float(oe.mean()), 6),
                "kl_online_dH": round(float(dh.mean()), 6),
                "kl_off_on": round(float(oo.mean()), 6),
                "rel_dH_vs_oe_pct": round(100.0 * (dh.mean() - oe.mean()) / max(oe.mean(), 1e-12), 2),
                "rel_off_on_vs_oe_pct": round(100.0 * (oo.mean() - oe.mean()) / max(oe.mean(), 1e-12), 2),
                "rel_off_on_vs_dH_pct": round(100.0 * (oo.mean() - dh.mean()) / max(dh.mean(), 1e-12), 2),
            }
        off_on_byte_audit[rkey] = sub_res

    # Qwen32K outlier sensitivity audit
    q32_pp = data_25["qwen7b_32k"]["per_prompt"]
    q32_outlier_audit = {}
    for pol in ("alloc_cast_dH_256", "alloc_cast_offline_plus_online_prot", "alloc_cast_contrib_weighted"):
        va = np.array([p["policies"][pol]["next_token_kl"] for p in q32_pp])
        vb = np.array([p["policies"]["alloc_current_output_error"]["next_token_kl"] for p in q32_pp])
        d = va - vb
        # Remove top-2 largest |d| prompts AND remove top-2 most adverse prompts
        ord_abs = np.argsort(np.abs(d))[:-2]
        ord_adv = np.argsort(d)[:-2]
        q32_outlier_audit[pol] = {
            "all_30": paired_full_stats(va, vb, seed=20261213),
            "excl_top2_abs_diff": {
                "n": 28,
                "mean_a": round(float(va[ord_abs].mean()), 6),
                "mean_b": round(float(vb[ord_abs].mean()), 6),
                "rel_pct": round(100.0 * (va[ord_abs].mean() - vb[ord_abs].mean()) / vb[ord_abs].mean(), 2),
            },
            "excl_top2_adverse": {
                "n": 28,
                "mean_a": round(float(va[ord_adv].mean()), 6),
                "mean_b": round(float(vb[ord_adv].mean()), 6),
                "rel_pct": round(100.0 * (va[ord_adv].mean() - vb[ord_adv].mean()) / vb[ord_adv].mean(), 2),
            },
        }

    # -------------------------------------------------------------------------
    # 3. Task 6 — Separate LongBench vs RULER & Official LongBench Task Scoring
    # -------------------------------------------------------------------------
    task_level_breakdown: dict[str, Any] = {}
    lb_truncation_check = {"max_preview_len": 0, "pct_at_100_chars": 0.0}
    prev_lens = []

    for rkey, model, ctx, _ in RUNS_25:
        pp = data_25[rkey]["per_prompt"]
        by_bmk: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in pp:
            if p["benchmark"].startswith("longbench"):
                by_bmk["longbench_all"].append(p)
                by_bmk[p["benchmark"]].append(p)
            else:
                by_bmk["ruler_all"].append(p)
                by_bmk[p["category"]].append(p)

        run_tbl = {}
        for grp, sub in sorted(by_bmk.items()):
            full_ok = [p["policies"]["full_kv"]["em"] >= 0.5 for p in sub]
            n_ok = sum(full_ok)
            grp_pols = {}
            for pol in ("full_kv", "uniform_k4v2", "kvtuner_layerwise", "ratequant_waterfilling",
                        "alloc_current_output_error", "alloc_cast_dH_256",
                        "alloc_cast_contrib_weighted", "alloc_cast_offline_plus_online_prot"):
                recs = [p["policies"][pol] for p in sub]
                for r in recs:
                    prev_lens.append(len(r.get("generated_preview", "")))
                c2c = int(sum(1 for r, ok in zip(recs, full_ok) if ok and r["em"] >= 0.5))
                c2i = int(sum(1 for r, ok in zip(recs, full_ok) if ok and r["em"] < 0.5))
                i2c = int(sum(1 for r, ok in zip(recs, full_ok) if (not ok) and r["em"] >= 0.5))
                i2i = int(sum(1 for r, ok in zip(recs, full_ok) if (not ok) and r["em"] < 0.5))

                # Official LongBench task-specific metric on LongBench subsets!
                off_scores = []
                if grp.startswith("longbench") and lb_official_answers:
                    for p in sub:
                        did = p["doc_id"]
                        pred = p["policies"][pol].get("generated_preview", "")
                        gts = lb_official_answers.get(did, [p["expected_answer"]])
                        if p["benchmark"] == "longbench_lcc":
                            sc = max(lb_code_sim_score(pred, g) for g in gts)
                        else:
                            sc = max(lb_qa_f1_score(pred, g) for g in gts)
                        off_scores.append(sc)

                entry = {
                    "n": len(sub),
                    "kl_mean": round(float(np.mean([r["next_token_kl"] for r in recs])), 6),
                    "ppl_mean": round(float(np.mean([r["perplexity"] for r in recs])), 4),
                    "tf_agree_mean": round(float(np.mean([r["tf_greedy_agree"] for r in recs])), 4),
                    "em_mean": round(float(np.mean([r["em"] for r in recs])), 4),
                    "f1_mean": round(float(np.mean([r["f1"] for r in recs])), 4),
                    "full_kv_pres": round(c2c / max(n_ok, 1), 4) if n_ok > 0 else None,
                    "transitions": {"c_to_c": c2c, "c_to_i": c2i, "i_to_c": i2c, "i_to_i": i2i},
                }
                if off_scores:
                    entry["official_longbench_score_mean"] = round(float(np.mean(off_scores)), 4)
                grp_pols[pol] = entry
            run_tbl[grp] = grp_pols
        task_level_breakdown[rkey] = run_tbl

    if prev_lens:
        lb_truncation_check = {
            "max_preview_len": max(prev_lens),
            "frac_at_100_chars": round(sum(1 for x in prev_lens if x >= 100) / len(prev_lens), 4),
        }

    # -------------------------------------------------------------------------
    # 4. Task 7 & Task 1 — P1/P3/P4 Offline Suite & P6 Streaming Audit
    # -------------------------------------------------------------------------
    p1_p3_p4_audit = {}
    for fn in sorted(P3_DIR.glob("p1_p3_p4_*.json")):
        d = json.loads(fn.read_text())
        p1_p3_p4_audit[fn.stem] = {
            "model_id": d["model_id"],
            "revision": d.get("revision", ""),
            "max_length": d["max_length"],
            "layers": d["layers"],
            "n_heads_profiled": d["n_heads_profiled"],
            "p1_4bit_1pct": {
                k: v["dH_mean"]
                for k, v in d["p1_ten_way_protection_ablation"]["4bit"]["1.00pct"].items()
            },
            "p1_4bit_2pct": {
                k: v["dH_mean"]
                for k, v in d["p1_ten_way_protection_ablation"]["4bit"]["2.00pct"].items()
            },
            "p3_25pct": d["p3_objective_isolated_allocation"]["25pct"],
            "p3_horizon_25pct": d["p3_horizon_sweep_25pct"],
            "p3_horizon_31pct": d["p3_horizon_sweep_31pct"],
            "p4_baselines": d["p4_contemporary_baselines"],
        }

    p6_audit = {}
    for fn in sorted(P3_DIR.glob("p6_streaming_*.json")):
        d = json.loads(fn.read_text())
        p6_audit[fn.stem] = {
            "model_id": d["model_id"],
            "n_blocks": d["n_blocks"],
            "tokens_per_block": d["tokens_per_block"],
            "total_stream_tokens": d["total_stream_tokens"],
            "policies": {
                m: {
                    "final_physical_byte_ratio": v["final_physical_byte_ratio"],
                    "sealed_blocks_per_head": v["sealed_blocks_per_head"],
                    "final_step_kl_vs_full": v["final_step_kl_vs_full"],
                    "delayed_retrieval_em_mean": v["delayed_retrieval_em_mean"],
                    "delayed_retrieval_f1_mean": v["delayed_retrieval_f1_mean"],
                    "cumulative_max_tau_cert": v["cumulative_max_tau_cert"],
                    "total_maintenance_ms": v["total_maintenance_ms"],
                    "per_block_em": [nd["em"] for nd in v["per_block_needles"]],
                    "boundary_trajectory": v["boundary_trajectory"],
                }
                for m, v in d["policies"].items()
            },
        }

    # -------------------------------------------------------------------------
    # 5. Task 8 — Complete 11-Item Systems & Memory Audit (All 6 P7 CUDA Runs)
    # -------------------------------------------------------------------------
    p7_audit = {}
    for fn in sorted(P3_DIR.glob("p7_runtime_*.json")):
        d = json.loads(fn.read_text())
        pol_out = {}
        full_r = d["policies"]["full_kv"]
        full_b1_tps = 1000.0 / max(full_r["tpot_ms_mean"], 1e-6)
        full_proj_agg = full_r["serving_capacity_estimate"]["projected_aggregate_tok_per_sec_at_max_batch"]
        for pname, r in d["policies"].items():
            sc = r["serving_capacity_estimate"]
            b1_tps = 1000.0 / max(r["tpot_ms_mean"], 1e-6)
            proj_agg = sc["projected_aggregate_tok_per_sec_at_max_batch"]
            g512_full = full_r["measured_wall_clock_e2e"].get("G_512_measured_wall_ms")
            g512_cur = r["measured_wall_clock_e2e"].get("G_512_measured_wall_ms")
            pol_out[pname] = {
                "1_persistent_packed_kv_mb_post_decode": r["physical_persistent_mb"],
                "1b_pre_decode_byte_ratio": r["physical_byte_ratio"],
                "2_cuda_live_cache_delta_mb_pre_decode": r["cuda_live_cache_delta_mb"],
                "3a_peak_prefill_device_mb": r["peak_prefill_device_mb"],
                "3b_peak_decode_device_mb": r["peak_decode_device_mb"],
                "4_transient_single_layer_mb": r["transient_single_layer_mb"],
                "5_model_base_alloc_mb": sc["model_base_alloc_mb"],
                "5b_device_total_vram_mb": sc["device_total_vram_mb"],
                "5c_available_kv_vram_mb": sc["available_kv_vram_mb"],
                "6a_prefill_ms": r["prefill_ms"],
                "6b_profile_ms": r["profile_ms"],
                "6c_pack_ms": r["pack_ms"],
                "6d_total_compression_ms": r["total_compression_ms"],
                "7_verified_sdpa_backend": r["verified_sdpa_backend"],
                "8a_ttft_ms": r["ttft_ms"],
                "8b_batch1_tpot_mean_ms": r["tpot_ms_mean"],
                "8c_batch1_dequant_ms_per_tok": r["dequant_ms_per_tok"],
                "8d_batch1_measured_wall_e2e": r["measured_wall_clock_e2e"],
                "8f_batch1_e2e_speedup_G512_vs_full": (
                    round(g512_full / max(g512_cur, 1e-6), 3)
                    if (g512_full is not None and g512_cur is not None) else None
                ),
                "9_max_sustainable_batch_size": sc["max_sustainable_batch_size"],
                "9b_capacity_multiplier_vs_full": r["capacity_multiplier_vs_full"],
                "10_actual_measured_batch1_tok_per_sec": round(b1_tps, 2),
                "10b_actual_batch1_tps_ratio_vs_full": round(b1_tps / full_b1_tps, 3),
                "11_projected_max_batch_agg_tok_per_sec": proj_agg,
                "11b_projected_agg_tps_delta_pct_vs_full": round(100.0 * (proj_agg - full_proj_agg) / max(full_proj_agg, 1e-6), 1),
            }
        p7_audit[fn.stem] = {
            "model_id": d["model_id"],
            "seq_len": d["seq_len"],
            "gpu_name": d["gpu_name"],
            "dtype": d["dtype"],
            "offline_calibration_ms_separate": d["offline_calibration_ms_separate"],
            "policies": pol_out,
        }

    # -------------------------------------------------------------------------
    # Save Full Machine-Readable Audit Ledger
    # -------------------------------------------------------------------------
    audit_obj = {
        "audit_title": "CAST Paper III — Publication Pass 1 Comprehensive Raw-Artifact & Statistical Audit",
        "pass3_baseline_commit": "e5a13ef",
        "pre_pub1_snapshot_commit": "89dd433",
        "experimental_units_audit": {
            "total_active_25pct_observations": 460,
            "unique_exact_doc_ids": len(set(pooled_cluster_180)),
            "unique_base_clusters_collapsing_ruler_len": len(set(pooled_cluster_100)),
            "longbench_docs_shared_across_4_runs": 50,
            "longbench_docs_identical_length_4k_8k_per_model": 19,
            "ruler_4k_shared_across_2_models": 50,
            "ruler_8k_shared_across_2_models": 50,
            "ruler_32k_shared_across_2_models": 30,
            "max_kl_reproduction_discrepancy_vs_json_summary": round(max_summary_repro_err, 12),
        },
        "table4_reconciliation_25pct_all_rows": reconciliation_rows,
        "table4_reconciliation_20pct_floor_rows": rows_b20,
        "pooled_460_summary": pooled_summary,
        "primary_online_6cell_gate_a": primary_online_6cell,
        "per_run_12test_and_global_72test_stats": per_run_stats,
        "pooled_and_clustered_comparisons": pooled_comparisons,
        "factorial_4k_audit": factorial_audit,
        "off_on_byte_offset_and_length_audit": off_on_byte_audit,
        "qwen32k_outlier_sensitivity_audit": q32_outlier_audit,
        "task_level_longbench_vs_ruler_breakdown": task_level_breakdown,
        "longbench_preview_truncation_audit": lb_truncation_check,
        "p1_p3_p4_offline_audit": p1_p3_p4_audit,
        "p6_streaming_audit": p6_audit,
        "p7_systems_11item_audit": p7_audit,
    }

    out_path = P3_DIR / "pub1_comprehensive_audit.json"
    out_path.write_text(json.dumps(audit_obj, indent=2))
    print(f"Wrote comprehensive audit -> {out_path} ({out_path.stat().st_size:,} bytes)")

    # Print executive highlights for immediate inspection
    print("\n=== PRIMARY ONLINE 6-CELL (alloc_cast_dH_256 vs alloc_current_output_error) ===")
    for r in primary_online_6cell:
        print(f"  {r['run']:11s} n={r['n_obs']:3d} dH={r['mean_dH']:.5f} OE={r['mean_out_err']:.5f} rel={r['rel_mean_pct']:+6.2f}% W/T/L={r['wins_ties_losses']['wins_a']}/{r['wins_ties_losses']['ties']}/{r['wins_ties_losses']['losses_a']} p_t={r['p_t_str']} p_W={r['p_wilcoxon_str']} p_S={r['p_sign_str']} holm6_W={r['holm_6cell_wilcoxon']['holm_p_adj_str']} holm6_S={r['holm_6cell_sign']['holm_p_adj_str']}")

    print("\n=== POOLED & CLUSTER-AWARE COMPARISONS (180 unique doc clusters vs 460 obs) ===")
    for cname in ("alloc_cast_dH_256 - alloc_current_output_error",
                  "alloc_cast_offline_plus_online_prot - alloc_current_output_error",
                  "alloc_cast_offline_plus_online_prot - alloc_cast_dH_256",
                  "alloc_cast_contrib_weighted - alloc_current_output_error",
                  "alloc_cast_dH_256 - uniform_k4v2",
                  "alloc_cast_dH_256 - ratequant_waterfilling",
                  "alloc_cast_dH_256 - kvtuner_layerwise"):
        c = pooled_comparisons[cname]
        cl = c["cluster_aware"]
        print(f"  {cname}")
        print(f"    obs(460): mean_d={c['abs_diff_mean']:+.6f} ({c['rel_mean_pct']:+.2f}%) med_d={c['abs_diff_median']:+.6f} trim5={c['abs_diff_trim5']:+.6f} CI={c['boot_ci95_obs']} p_W={c['p_wilcoxon_str']} p_S={c['p_sign_str']} p_t={c['p_t_str']}")
        print(f"    cl(180):  w_CI={cl['cluster_weighted_boot_ci95']} eq_CI={cl['cluster_equal_weight_boot_ci95']} W/T/L={cl['cluster_wins_ties_losses']['wins_a']}/{cl['cluster_wins_ties_losses']['ties']}/{cl['cluster_wins_ties_losses']['losses_a']} p_W={cl['cluster_p_wilcoxon_str']} p_S={cl['cluster_p_sign_str']} p_t={cl['cluster_p_t_str']}")

    print("\n=== OFF+ON BYTE OFFSET DECOMPOSITION (Full-Length LB vs Short LB vs RULER) ===")
    for rkey, sub in off_on_byte_audit.items():
        print(f"  {rkey}:")
        for sn, v in sub.items():
            print(f"    {sn:14s} n={v['n']:2d} B(on/oo)={v['mean_b_online']:.4f}/{v['mean_b_off_on']:.4f} OE={v['kl_out_err']:.5f} dH={v['kl_online_dH']:.5f}({v['rel_dH_vs_oe_pct']:+.1f}%) OO={v['kl_off_on']:.5f}({v['rel_off_on_vs_oe_pct']:+.1f}% vs OE, {v['rel_off_on_vs_dH_pct']:+.1f}% vs dH)")

    print("\n=== OFFICIAL LONGBENCH TASK SCORING (QA F1 multi-answer & LCC code sim) ===")
    for rkey in ("qwen7b_4k", "qwen7b_8k", "llama8b_4k", "llama8b_8k"):
        lb = task_level_breakdown[rkey]["longbench_all"]
        print(f"  {rkey} LongBench (n=50):")
        for pol in ("full_kv", "uniform_k4v2", "kvtuner_layerwise", "ratequant_waterfilling",
                    "alloc_current_output_error", "alloc_cast_dH_256", "alloc_cast_offline_plus_online_prot"):
            v = lb[pol]
            print(f"    {pol:36s}: KL={v['kl_mean']:.5f} PPL={v['ppl_mean']:.2f} EM={v['em_mean']:.3f} F1_p5={v['f1_mean']:.3f} Off_LB={v.get('official_longbench_score_mean')} trans={v['transitions']}")


if __name__ == "__main__":
    main()
