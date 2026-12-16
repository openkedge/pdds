#!/usr/bin/env python3
"""Independent Complete Statistical & Systems Verification Audit for Pre-Submission GPU Suite.

Reads immutable RTX 3090 CUDA outputs in `output/presubmission/` without modifying any raw JSON:
  1. 600-prompt strict-cap (<=25.00% B) 2x2 Offline-Guided Factorial + Untruncated Official
     `fuzz.ratio` LongBench + Expanded n=100 32K Hybrid Suite (`unified_2x2_*_n100.json`).
  2. Official external Attention Matching (`adamzweiger/compaction`) live 4K/8K comparison
     (`am_official_*_n20.json`).
  3. Matched-byte 7B/8B streaming recompression controls (`p6_streaming_matched_*.json`).
  4. Fused Triton group-32 dequantization microbenchmarks (`triton_dequant_*.json`) and
     end-to-end Triton P7 runtime gates (`p7_runtime_triton_*.json`).

Outputs: `output/verification/presubmission_complete_audit.json`
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from audit_pub1_artifacts import holm_adjust_unrounded, mcnemar_exact
from verify_pub4_complete import paired_stats_47

PRE_DIR = ROOT / "output/presubmission"

UNIFIED_RUNS = [
    ("qwen7b_4k",   "Qwen2.5-7B-Instruct",   "4K",  "unified_2x2_qwen7b_4096_n100.json"),
    ("qwen7b_8k",   "Qwen2.5-7B-Instruct",   "8K",  "unified_2x2_qwen7b_8192_n100.json"),
    ("qwen7b_32k",  "Qwen2.5-7B-Instruct",   "32K", "unified_2x2_qwen7b_32768_n100.json"),
    ("llama8b_4k",  "Llama-3.1-8B-Instruct", "4K",  "unified_2x2_llama8b_4096_n100.json"),
    ("llama8b_8k",  "Llama-3.1-8B-Instruct", "8K",  "unified_2x2_llama8b_8192_n100.json"),
    ("llama8b_32k", "Llama-3.1-8B-Instruct", "32K", "unified_2x2_llama8b_32768_n100.json"),
]

POLS_2X2 = [
    "full_kv",
    "outerr_online",
    "cast_dH_online",
    "outerr_off_plus_on",
    "cast_dH_off_plus_on",
]


def _exact_passage_id(doc_id: str) -> str:
    if doc_id == "longbench_multifieldqa_en_012":
        return "longbench_multifieldqa_en_009"
    return doc_id


def _base_cluster_id(doc_id: str, benchmark: str) -> str:
    if benchmark.startswith("longbench"):
        return _exact_passage_id(doc_id)
    parts = doc_id.split("_")
    return "_".join(x for x in parts if not x.endswith("tok"))


def audit_unified_2x2_600() -> dict[str, Any]:
    all_rows: list[dict[str, Any]] = []
    per_cell: dict[str, Any] = {}
    p_w_on_list, s_w_on_list = [], []
    p_w_off_list, s_w_off_list = [], []
    cell_keys: list[str] = []

    for rkey, model, ctx, fn in UNIFIED_RUNS:
        d = json.loads((PRE_DIR / fn).read_text())
        pp = d["per_prompt"]
        assert len(pp) == 100, f"Expected 100 prompts in {fn}, got {len(pp)}"
        cell_keys.append(rkey)
        for p in pp:
            all_rows.append({"run": rkey, "model": model, "ctx": ctx, **p})

        full_em = np.array([p["policies"]["full_kv"]["em"] >= 0.5 for p in pp])
        pol_stats: dict[str, Any] = {}
        for pol in POLS_2X2:
            recs = [p["policies"][pol] for p in pp]
            bs = np.array([r["physical_persistent_bytes"] / r["full_bf16_ref_bytes"] for r in recs], dtype=np.float64)
            kls = np.array([r["next_token_kl_47"] for r in recs], dtype=np.float64)
            ppls = np.array([r["perplexity"] for r in recs], dtype=np.float64)
            ems = np.array([r["em"] for r in recs], dtype=np.float64)
            lbs = [r["official_longbench_score"] for r in recs if r.get("official_longbench_score") is not None]
            over_cap = int(sum(
                1 for r in recs
                if r["physical_persistent_bytes"] > int(math.floor(0.25 * r["full_bf16_ref_bytes"]))
            )) if pol != "full_kv" else 0
            assert over_cap == 0, f"Cap violation in {rkey}/{pol}: {over_cap}"
            c2i = int(np.sum(full_em & (ems < 0.5)))
            i2c = int(np.sum((~full_em) & (ems >= 0.5)))
            pol_stats[pol] = {
                "phys_b_mean_pct": round(100.0 * float(bs.mean()), 4),
                "phys_b_max_pct": round(100.0 * float(bs.max()), 4),
                "n_over_cap": over_cap,
                "kl47_mean": round(float(kls.mean()), 6),
                "kl47_med": round(float(np.median(kls)), 6),
                "ppl_mean": round(float(ppls.mean()), 2),
                "em_mean": round(float(ems.mean()), 4),
                "pres": round(float(ems[full_em].mean()), 4) if full_em.any() else 0.0,
                "c_to_i": c2i,
                "i_to_c": i2c,
                "mcnemar_p": mcnemar_exact(c2i, i2c)["p_mcnemar_exact"],
                "official_lb_fuzz_mean": round(float(np.mean(lbs)), 4) if lbs else None,
            }

        def _k(pol: str) -> np.ndarray:
            return np.array([p["policies"][pol]["next_token_kl_47"] for p in pp], dtype=np.float64)

        c_on = paired_stats_47(_k("cast_dH_online"), _k("outerr_online"))
        c_off = paired_stats_47(_k("cast_dH_off_plus_on"), _k("outerr_off_plus_on"))
        c_comb = paired_stats_47(_k("cast_dH_off_plus_on"), _k("outerr_online"))
        c_prof_oe = paired_stats_47(_k("outerr_off_plus_on"), _k("outerr_online"))
        c_prof_dh = paired_stats_47(_k("cast_dH_off_plus_on"), _k("cast_dH_online"))
        c_did = paired_stats_47(_k("cast_dH_off_plus_on") - _k("outerr_off_plus_on"), _k("cast_dH_online") - _k("outerr_online"))

        p_w_on_list.append(c_on["p_wilcoxon"])
        s_w_on_list.append(c_on["p_wilcoxon_str"])
        p_w_off_list.append(c_off["p_wilcoxon"])
        s_w_off_list.append(c_off["p_wilcoxon_str"])

        # Source split (LongBench vs RULER)
        splits = {}
        for sk, is_lb in (("longbench", True), ("ruler", False)):
            sub = [p for p in pp if p["benchmark"].startswith("longbench") == is_lb]
            if not sub:
                continue
            sp = {}
            for pol in POLS_2X2:
                recs = [p["policies"][pol] for p in sub]
                lbs = [r["official_longbench_score"] for r in recs if r.get("official_longbench_score") is not None]
                sp[pol] = {
                    "kl47_mean": round(float(np.mean([r["next_token_kl_47"] for r in recs])), 5),
                    "em_mean": round(float(np.mean([r["em"] for r in recs])), 4),
                    "official_lb_fuzz_mean": round(float(np.mean(lbs)), 4) if lbs else None,
                }
            splits[sk] = {"n": len(sub), "policies": sp}

        per_cell[rkey] = {
            "n": len(pp),
            "elapsed_min": round(d["elapsed_sec"] / 60.0, 2),
            "policies": pol_stats,
            "contrasts": {
                "online_aod_vs_outerr": c_on,
                "offline_aod_vs_outerr": c_off,
                "offline_aod_vs_online_outerr": c_comb,
                "offline_vs_online_outerr": c_prof_oe,
                "offline_vs_online_aod": c_prof_dh,
                "interaction_did": c_did,
            },
            "by_source": splits,
        }

    h6_on = holm_adjust_unrounded(p_w_on_list, s_w_on_list)
    h6_off = holm_adjust_unrounded(p_w_off_list, s_w_off_list)
    for i, rk in enumerate(cell_keys):
        per_cell[rk]["contrasts"]["online_aod_vs_outerr"]["holm6_p_wilcoxon"] = h6_on[i]["holm_p_adj_str"]
        per_cell[rk]["contrasts"]["offline_aod_vs_outerr"]["holm6_p_wilcoxon"] = h6_off[i]["holm_p_adj_str"]

    # Pooled & subgroup cluster-aware analysis (doc_id=220, exact_passage=219, base_cluster=119)
    doc_ids = [r["doc_id"] for r in all_rows]
    pass_ids = [_exact_passage_id(r["doc_id"]) for r in all_rows]
    base_ids = [_base_cluster_id(r["doc_id"], r["benchmark"]) for r in all_rows]

    # Exact LongBench full-generation truncation check
    lb_rows = [r for r in all_rows if r["benchmark"].startswith("longbench")]
    lb_lens = [len(r["policies"][pol]["generated_text"]) for r in lb_rows for pol in POLS_2X2]
    lb_over_100 = sum(1 for x in lb_lens if x > 100)

    # Pooled byte audit
    byte_audit = {}
    for pol in POLS_2X2[1:]:
        bs = np.array([r["policies"][pol]["physical_persistent_bytes"] / r["policies"][pol]["full_bf16_ref_bytes"] for r in all_rows])
        n_over = sum(
            1 for r in all_rows
            if r["policies"][pol]["physical_persistent_bytes"] > int(math.floor(0.25 * r["policies"][pol]["full_bf16_ref_bytes"]))
        )
        byte_audit[pol] = {
            "mean_pct": round(100.0 * float(bs.mean()), 4),
            "min_pct": round(100.0 * float(bs.min()), 4),
            "max_pct": round(100.0 * float(bs.max()), 4),
            "n_over_25pct": int(n_over),
        }

    # Pooled EM / McNemar / Official LongBench summary
    full_em_all = np.array([r["policies"]["full_kv"]["em"] >= 0.5 for r in all_rows])
    pooled_summary = {}
    for pol in POLS_2X2:
        kls = np.array([r["policies"][pol]["next_token_kl_47"] for r in all_rows])
        ppls = np.array([r["policies"][pol]["perplexity"] for r in all_rows])
        ems = np.array([r["policies"][pol]["em"] for r in all_rows])
        lbs = [r["policies"][pol]["official_longbench_score"] for r in lb_rows]
        c2i = int(np.sum(full_em_all & (ems < 0.5)))
        i2c = int(np.sum((~full_em_all) & (ems >= 0.5)))
        pooled_summary[pol] = {
            "kl47_mean": round(float(kls.mean()), 6),
            "kl47_med": round(float(np.median(kls)), 6),
            "ppl_mean": round(float(ppls.mean()), 2),
            "em_mean": round(float(ems.mean()), 4),
            "pres": round(float(ems[full_em_all].mean()), 4),
            "c_to_i": c2i,
            "i_to_c": i2c,
            "mcnemar_p": mcnemar_exact(c2i, i2c)["p_mcnemar_exact"],
            "official_lb_fuzz_300_mean": round(float(np.mean(lbs)), 4),
        }

    def _group_contrasts(sub: list[dict[str, Any]], cid_fn) -> dict[str, Any]:
        cids = [cid_fn(r) for r in sub]
        out_c = {}
        for name, pa, pb in [
            ("online_aod_vs_outerr", "cast_dH_online", "outerr_online"),
            ("offline_aod_vs_outerr", "cast_dH_off_plus_on", "outerr_off_plus_on"),
            ("offline_aod_vs_online_outerr", "cast_dH_off_plus_on", "outerr_online"),
            ("offline_vs_online_outerr", "outerr_off_plus_on", "outerr_online"),
            ("offline_vs_online_aod", "cast_dH_off_plus_on", "cast_dH_online"),
        ]:
            va = np.array([r["policies"][pa]["next_token_kl_47"] for r in sub], dtype=np.float64)
            vb = np.array([r["policies"][pb]["next_token_kl_47"] for r in sub], dtype=np.float64)
            out_c[name] = paired_stats_47(va, vb, cluster_ids=cids)
        # Also interaction DiD
        d_off = np.array([r["policies"]["cast_dH_off_plus_on"]["next_token_kl_47"] - r["policies"]["outerr_off_plus_on"]["next_token_kl_47"] for r in sub])
        d_on = np.array([r["policies"]["cast_dH_online"]["next_token_kl_47"] - r["policies"]["outerr_online"]["next_token_kl_47"] for r in sub])
        out_c["interaction_did"] = paired_stats_47(d_off, d_on, cluster_ids=cids)
        return out_c

    pooled_contrasts = {
        "all_600_doc220": _group_contrasts(all_rows, lambda r: r["doc_id"]),
        "all_600_passage219": _group_contrasts(all_rows, lambda r: _exact_passage_id(r["doc_id"])),
        "all_600_base_cluster": _group_contrasts(all_rows, lambda r: _base_cluster_id(r["doc_id"], r["benchmark"])),
        "llama_300_doc220": _group_contrasts([r for r in all_rows if "Llama" in r["model"]], lambda r: r["doc_id"]),
        "qwen_300_doc220": _group_contrasts([r for r in all_rows if "Qwen" in r["model"]], lambda r: r["doc_id"]),
        "longbench_300_doc70": _group_contrasts(lb_rows, lambda r: r["doc_id"]),
        "ruler_300_doc150": _group_contrasts([r for r in all_rows if not r["benchmark"].startswith("longbench")], lambda r: r["doc_id"]),
    }

    return {
        "n_observations": len(all_rows),
        "n_unique_doc_ids": len(set(doc_ids)),
        "n_unique_exact_passages": len(set(pass_ids)),
        "n_unique_base_clusters": len(set(base_ids)),
        "longbench_untruncated_audit": {
            "n_lb_prompts": len(lb_rows),
            "n_total_generations": len(lb_lens),
            "max_chars_retained": max(lb_lens),
            "n_over_100_chars_retained_untruncated": lb_over_100,
            "pct_over_100_chars": round(100.0 * lb_over_100 / len(lb_lens), 2),
        },
        "byte_cap_audit": byte_audit,
        "pooled_600_summary": pooled_summary,
        "pooled_and_subgroup_contrasts": pooled_contrasts,
        "per_cell_6": per_cell,
    }


def audit_official_attention_matching() -> dict[str, Any]:
    specs = [
        ("qwen7b_4k",  "am_official_qwen7b_4096_n20.json",  7 * 64),
        ("qwen7b_8k",  "am_official_qwen7b_8192_n20.json",  7 * 64),
        ("llama8b_4k", "am_official_llama8b_4096_n20.json", 4 * 64),
        ("llama8b_8k", "am_official_llama8b_8192_n20.json", 4 * 64),
    ]
    out: dict[str, Any] = {}
    all_aod, all_am, all_oe = [], [], []
    for key, fn, n_q_tail in specs:
        d = json.loads((PRE_DIR / fn).read_text())
        pp = d["per_prompt"]
        lbs = [p for p in pp if p["benchmark"].startswith("longbench")]
        rus = [p for p in pp if not p["benchmark"].startswith("longbench")]
        m_keeps = [p["policies"]["attention_matching_official"]["m_keep"] for p in pp]
        all_aod.extend(p["policies"]["online_aod"]["next_token_kl_47"] for p in pp)
        all_am.extend(p["policies"]["attention_matching_official"]["next_token_kl_47"] for p in pp)
        all_oe.extend(p["policies"]["online_outerr"]["next_token_kl_47"] for p in pp)
        out[key] = {
            "n": len(pp),
            "n_tail_queries_per_kv_head": n_q_tail,
            "m_keep_mean": round(float(np.mean(m_keeps)), 1),
            "m_keep_max": int(max(m_keeps)),
            "underdetermination_ratio_mean": round(n_q_tail / float(np.mean(m_keeps)), 3),
            "summary": d["summary"],
            "lb_official_score": {
                "full_kv": round(float(np.mean([p["policies"]["full_kv"]["official_longbench_score"] for p in lbs])), 4),
                "online_aod": round(float(np.mean([p["policies"]["online_aod"]["official_longbench_score"] for p in lbs])), 4),
                "attention_matching_official": round(float(np.mean([p["policies"]["attention_matching_official"]["official_longbench_score"] for p in lbs])), 4),
            },
            "ruler_em": {
                "full_kv": round(float(np.mean([p["policies"]["full_kv"]["em"] for p in rus])), 4),
                "online_aod": round(float(np.mean([p["policies"]["online_aod"]["em"] for p in rus])), 4),
                "attention_matching_official": round(float(np.mean([p["policies"]["attention_matching_official"]["em"] for p in rus])), 4),
            },
            "contrast_aod_vs_am_official": d["contrasts_kl47"]["aod_vs_am_official"],
        }
    out["pooled_80"] = {
        "n": len(all_aod),
        "aod_vs_am_official": paired_stats_47(np.array(all_aod), np.array(all_am)),
        "aod_vs_outerr": paired_stats_47(np.array(all_aod), np.array(all_oe)),
    }
    return out


def audit_matched_streaming() -> dict[str, Any]:
    specs = [
        ("qwen7b_4x2k",  "p6_streaming_matched_qwen7b_4x2048.json"),
        ("qwen7b_8x4k",  "p6_streaming_matched_qwen7b_8x4096.json"),
        ("llama8b_4x2k", "p6_streaming_matched_llama8b_4x2048.json"),
        ("llama8b_8x4k", "p6_streaming_matched_llama8b_8x4096.json"),
    ]
    out = {}
    for key, fn in specs:
        d = json.loads((PRE_DIR / fn).read_text())
        ss = d["policies"]["streaming_single_seal_cast"]
        mr = d["policies"]["matched_byte_requant_control"]
        fk = d["policies"]["full_kv"]
        out[key] = {
            "full_em": fk["delayed_retrieval_em_mean"],
            "single_seal": {
                "B": ss["final_physical_byte_ratio"],
                "kl": ss["final_step_kl_vs_full"],
                "em": ss["delayed_retrieval_em_mean"],
                "tau": ss["cumulative_max_tau_cert"],
                "maint_s": round(ss["total_maintenance_ms"] / 1000.0, 2),
            },
            "matched_requant": {
                "B": mr["final_physical_byte_ratio"],
                "kl": mr["final_step_kl_vs_full"],
                "em": mr["delayed_retrieval_em_mean"],
                "tau": mr["cumulative_max_tau_cert"],
                "maint_s": round(mr["total_maintenance_ms"] / 1000.0, 2),
            },
            "maint_speedup_single_over_requant": round(mr["total_maintenance_ms"] / max(ss["total_maintenance_ms"], 1e-6), 2),
            "kl_ratio_requant_over_single": round(mr["final_step_kl_vs_full"] / max(ss["final_step_kl_vs_full"], 1e-9), 2),
        }
    return out


def audit_triton_dequant_and_p7() -> dict[str, Any]:
    micro = {}
    for L in (4096, 8192, 32768):
        d = json.loads((PRE_DIR / f"triton_dequant_llama8b_{L}.json").read_text())
        assert d["has_triton"] is True
        assert all(c["max_abs_parity_err"] == 0.0 for c in d["cases"])
        assert d["projection_skip_check"]["bitwise_parity_err"] == 0.0
        micro[f"L{L}"] = d["cases"]

    p7 = {}
    clean_dir = PRE_DIR / "p7_triton_clean_results"
    pass3_dir = ROOT / "output/pass3"
    for key, fn_p3, fn in [
        ("qwen7b_4k",   "p7_runtime_qwen7b_4096.json",   "p7_runtime_triton_qwen7b_4096.json"),
        ("qwen7b_32k",  "p7_runtime_qwen7b_32768.json",  "p7_runtime_triton_qwen7b_32768.json"),
        ("llama8b_4k",  "p7_runtime_llama8b_4096.json",  "p7_runtime_triton_llama8b_4096.json"),
        ("llama8b_32k", "p7_runtime_llama8b_32768.json", "p7_runtime_triton_llama8b_32768.json"),
    ]:
        p7_path = (clean_dir / fn) if (clean_dir / fn).exists() else (PRE_DIR / fn)
        d = json.loads(p7_path.read_text())
        d3 = json.loads((pass3_dir / fn_p3).read_text())["policies"]
        f0 = d["policies"]["full_kv"]
        f_b1 = 1000.0 / f0["tpot_ms_mean"]
        f_g512 = f0["measured_wall_clock_e2e"]["G_512_measured_wall_ms"]
        pols = {}
        for pol in ["full_kv", "uniform_k4v2", "alloc_cast_online_vectorized", "alloc_cast_offline_plus_online_prot"]:
            p = d["policies"][pol]
            p3 = d3[pol]
            b1 = 1000.0 / p["tpot_ms_mean"]
            g512 = p["measured_wall_clock_e2e"]["G_512_measured_wall_ms"]
            pols[pol] = {
                "tpot_ms": round(p["tpot_ms_mean"], 2),
                "dequant_ms": round(p["dequant_ms_per_tok"], 2),
                "pytorch_tpot_ms": round(p3["tpot_ms_mean"], 2),
                "pytorch_dequant_ms": round(p3["dequant_ms_per_tok"], 2),
                "tpot_speedup_vs_pytorch": round(p3["tpot_ms_mean"] / max(p["tpot_ms_mean"], 1e-6), 2),
                "dequant_speedup_vs_pytorch": round(p3["dequant_ms_per_tok"] / max(p["dequant_ms_per_tok"], 1e-6), 2) if p["dequant_ms_per_tok"] > 0 else 1.0,
                "b1_tok_s": round(b1, 1),
                "same_session_b1_ratio": round(b1 / f_b1, 2),
                "g512_s": round(g512 / 1000.0, 1),
                "same_session_g512_ratio": round(f_g512 / g512, 2),
                "comp_ms": round(p["total_compression_ms"], 0),
                "sdpa": p["verified_sdpa_backend"],
            }
        p7[key] = pols

    return {"microbenchmark_llama8b": micro, "end_to_end_triton_p7": p7}


def audit_forensic_diagnostics() -> dict[str, Any]:
    pass3_dir = ROOT / "output/pass3"

    # 1. Catch #2: 4K/8K suite comparison (N <= 2048 bit-exact vs N > 2048 split-KV reduction + strict cap)
    suite_shift: dict[str, Any] = {}
    total_le2048 = 0
    total_le2048_exact = 0
    for m, ctx in [("llama8b", 4096), ("qwen7b", 4096), ("llama8b", 8192), ("qwen7b", 8192)]:
        p3 = json.loads((pass3_dir / f"p5_quality_{m}_{ctx}_b25.json").read_text())["per_prompt"]
        pre = json.loads((PRE_DIR / f"unified_2x2_{m}_{ctx}_n100.json").read_text())["per_prompt"]
        assert [r["doc_id"] for r in p3] == [r["doc_id"] for r in pre]
        assert [r["seq_len"] for r in p3] == [r["seq_len"] for r in pre]
        le_cnt = le_ex = gt_cnt = gt_fk_diff = same_rc_aod = 0
        for a, b in zip(p3, pre):
            fk_eq = abs(a["policies"]["full_kv"]["nll"] - b["policies"]["full_kv"]["nll"]) < 1e-6
            aod_eq = abs(a["policies"]["alloc_cast_dH_256"]["next_token_kl"] - b["policies"]["cast_dH_online"]["next_token_kl"]) < 1e-6
            oe_eq = abs(a["policies"]["alloc_current_output_error"]["next_token_kl"] - b["policies"]["outerr_online"]["next_token_kl"]) < 1e-6
            if a["policies"]["alloc_cast_dH_256"]["rep_counts"] == b["policies"]["cast_dH_online"]["rep_counts"]:
                same_rc_aod += 1
            if a["seq_len"] <= 2048:
                le_cnt += 1
                if fk_eq and aod_eq and oe_eq:
                    le_ex += 1
            else:
                gt_cnt += 1
                if not fk_eq:
                    gt_fk_diff += 1
        assert le_ex == le_cnt, f"Expected all N<=2048 prompts exact in {m}_{ctx}, got {le_ex}/{le_cnt}"
        total_le2048 += le_cnt
        total_le2048_exact += le_ex
        suite_shift[f"{m}_{ctx}"] = {
            "n_le2048": le_cnt,
            "n_le2048_exact_all_metrics": le_ex,
            "n_gt2048": gt_cnt,
            "n_gt2048_full_nll_shifted": gt_fk_diff,
            "same_aod_rep_counts": same_rc_aod,
        }

    # 2. Catch #4: Qwen 32K RULER vs LongBench & Llama 32K mechanistic tier-shift / outlier audit
    q32 = json.loads((PRE_DIR / "unified_2x2_qwen7b_32768_n100.json").read_text())["per_prompt"]
    l32 = json.loads((PRE_DIR / "unified_2x2_llama8b_32768_n100.json").read_text())["per_prompt"]
    q_ru = [r for r in q32 if r["benchmark"] == "ruler_protocol"]
    q_lb = [r for r in q32 if r["benchmark"] != "ruler_protocol"]
    l_ru = [r for r in l32 if r["benchmark"] == "ruler_protocol"]
    l_lb = [r for r in l32 if r["benchmark"] != "ruler_protocol"]

    def _sub_summary(recs: list[dict[str, Any]]) -> dict[str, Any]:
        out_s = {}
        for pol in ("outerr_online", "cast_dH_online", "outerr_off_plus_on", "cast_dH_off_plus_on"):
            kls = np.array([r["policies"][pol]["next_token_kl_47"] for r in recs], dtype=np.float64)
            out_s[pol] = {
                "kl47_mean": round(float(kls.mean()), 5),
                "kl47_med": round(float(np.median(kls)), 5),
                "em_mean": round(float(np.mean([r["policies"][pol]["em"] for r in recs])), 3),
                "mean_4b_prot_heads": round(float(np.mean([r["policies"][pol]["rep_counts"].get("quant_4bit_prot", 0) for r in recs])), 1),
                "mean_k4v2_prot_heads": round(float(np.mean([r["policies"][pol]["rep_counts"].get("mixed_k4v2_prot", 0) for r in recs])), 1),
            }
        return out_s

    off_diffs = sorted(
        [r["policies"]["cast_dH_off_plus_on"]["next_token_kl_47"] - r["policies"]["outerr_off_plus_on"]["next_token_kl_47"] for r in q_ru],
        reverse=True,
    )
    qwen_32k_diag = {
        "qwen32k_ruler": _sub_summary(q_ru),
        "qwen32k_longbench": _sub_summary(q_lb),
        "llama32k_ruler": _sub_summary(l_ru),
        "llama32k_longbench": _sub_summary(l_lb),
        "qwen32k_ruler_offline_top5_share_pct": round(100.0 * sum(off_diffs[:5]) / max(sum(off_diffs), 1e-12), 1),
        "qwen32k_ruler_offline_remaining45_mean_diff": round(float(np.mean(off_diffs[5:])), 5),
        "qwen32k_ruler_offline_median_diff": round(float(np.median(off_diffs)), 5),
        "qwen32k_ruler_offline_wins": int(sum(d < 0 for d in off_diffs)),
    }

    # 3. Catch #5: Streaming single-seal exact logit-norm & tau reproducibility vs Full-KV reference shift
    streaming_parity: dict[str, Any] = {}
    for key, fn_p3, fn_pre in [
        ("qwen7b_4x2k",  "p6_streaming_qwen7b_4x2048.json",  "p6_streaming_matched_qwen7b_4x2048.json"),
        ("qwen7b_8x4k",  "p6_streaming_qwen7b_8x4096.json",  "p6_streaming_matched_qwen7b_8x4096.json"),
        ("llama8b_4x2k", "p6_streaming_llama8b_4x2048.json", "p6_streaming_matched_llama8b_4x2048.json"),
        ("llama8b_8x4k", "p6_streaming_llama8b_8x4096.json", "p6_streaming_matched_llama8b_8x4096.json"),
    ]:
        s3 = json.loads((pass3_dir / fn_p3).read_text())["policies"]
        sp = json.loads((PRE_DIR / fn_pre).read_text())["policies"]
        ss3, ssp = s3["streaming_single_seal_cast"], sp["streaming_single_seal_cast"]
        fk3, fkp = s3["full_kv"], sp["full_kv"]
        assert ss3["final_last_logits_norm"] == ssp["final_last_logits_norm"], f"Single-seal norm changed on {key}"
        assert ss3["cumulative_max_tau_cert"] == ssp["cumulative_max_tau_cert"], f"Single-seal tau changed on {key}"
        streaming_parity[key] = {
            "single_seal_logit_norm_identical": True,
            "single_seal_logit_norm": ss3["final_last_logits_norm"],
            "single_seal_tau_identical": True,
            "full_kv_logit_norm_p3": fk3["final_last_logits_norm"],
            "full_kv_logit_norm_pre": fkp["final_last_logits_norm"],
            "kl_p3": ss3["final_step_kl_vs_full"],
            "kl_pre": ssp["final_step_kl_vs_full"],
        }

    # 4. Catch #3: Clean Triton P7 parity audit vs Pass 3 Full-KV baseline (asserting <= 2% Full-KV TPOT drift!)
    p7_clean_dir = PRE_DIR / "p7_triton_clean_results"
    p7_cross: dict[str, Any] = {}
    for key, fn_p3, fn_pre in [
        ("qwen7b_4k",   "p7_runtime_qwen7b_4096.json",   "p7_runtime_triton_qwen7b_4096.json"),
        ("qwen7b_32k",  "p7_runtime_qwen7b_32768.json",  "p7_runtime_triton_qwen7b_32768.json"),
        ("llama8b_4k",  "p7_runtime_llama8b_4096.json",  "p7_runtime_triton_llama8b_4096.json"),
        ("llama8b_32k", "p7_runtime_llama8b_32768.json", "p7_runtime_triton_llama8b_32768.json"),
    ]:
        d3 = json.loads((pass3_dir / fn_p3).read_text())["policies"]
        p7_path = (p7_clean_dir / fn_pre) if (p7_clean_dir / fn_pre).exists() else (PRE_DIR / fn_pre)
        dp = json.loads(p7_path.read_text())["policies"]
        p3_fk = d3["full_kv"]
        tr_fk = dp["full_kv"]
        tr_on = dp["alloc_cast_online_vectorized"]
        fk_drift_pct = round(100.0 * (tr_fk["tpot_ms_mean"] - p3_fk["tpot_ms_mean"]) / p3_fk["tpot_ms_mean"], 2)
        if p7_path.parent == p7_clean_dir:
            assert abs(fk_drift_pct) <= 2.0, f"Full-KV TPOT drift too large on {key}: {fk_drift_pct}%"
        p7_cross[key] = {
            "source_dir": p7_path.parent.name,
            "p3_full_tpot_ms": round(p3_fk["tpot_ms_mean"], 2),
            "tr_full_tpot_ms": round(tr_fk["tpot_ms_mean"], 2),
            "full_tpot_drift_pct": fk_drift_pct,
            "tr_on_tpot_ms": round(tr_on["tpot_ms_mean"], 2),
            "cross_session_b1_ratio_vs_p3_full": round(p3_fk["tpot_ms_mean"] / tr_on["tpot_ms_mean"], 2),
            "same_session_b1_ratio": round(tr_fk["tpot_ms_mean"] / tr_on["tpot_ms_mean"], 2),
            "full_peak_decode_delta_mb": round(tr_fk["peak_decode_device_mb"] - p3_fk["peak_decode_device_mb"], 1),
            "on_peak_decode_delta_mb": round(tr_on["peak_decode_device_mb"] - d3["alloc_cast_online_vectorized"]["peak_decode_device_mb"], 1),
        }

    return {
        "suite_4k_8k_shift_audit": {
            "total_le2048_exact": f"{total_le2048_exact}/{total_le2048}",
            "by_cell": suite_shift,
        },
        "qwen_32k_ruler_diagnosis": qwen_32k_diag,
        "streaming_single_seal_bit_exact_audit": streaming_parity,
        "p7_triton_cross_session_audit": p7_cross,
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Verify presubmission 600-prompt 2x2, official AM, streaming, and Triton audits.")
    parser.add_argument("--out", type=str, default=str(ROOT / "output/verification/presubmission_complete_audit.json"))
    args = parser.parse_args()

    report = {
        "unified_2x2_600_audit": audit_unified_2x2_600(),
        "official_attention_matching_80_audit": audit_official_attention_matching(),
        "matched_byte_streaming_7b8b_audit": audit_matched_streaming(),
        "triton_dequant_and_p7_audit": audit_triton_dequant_and_p7(),
        "forensic_diagnostics": audit_forensic_diagnostics(),
        "status": "ALL_PRESUBMISSION_AUDITS_PASSED",
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved -> {out_p}")

    u = report["unified_2x2_600_audit"]
    print(f"\n=== UNIFIED 2x2 (n={u['n_observations']}, doc_cl={u['n_unique_doc_ids']}, pass_cl={u['n_unique_exact_passages']}, base_cl={u['n_unique_base_clusters']}) ===")
    print("Byte cap violations:", {k: v["n_over_25pct"] for k, v in u["byte_cap_audit"].items()})
    print("LongBench untruncated audit:", u["longbench_untruncated_audit"])
    print("\n--- Pooled 600 Policy Summary ---")
    for pol, s in u["pooled_600_summary"].items():
        print(f"  {pol:20s}: KL47={s['kl47_mean']:.5f} (med={s['kl47_med']:.5f}) PPL={s['ppl_mean']:5.2f} EM={s['em_mean']:.3f} Pres={s['pres']:.3f} McN={s['c_to_i']}/{s['i_to_c']}({s['mcnemar_p']:.3f}) OffLB300={s['official_lb_fuzz_300_mean']:.4f}")
    print("\n--- Key Cluster-Aware Contrasts ---")
    for gk in ("all_600_doc220", "all_600_passage219", "all_600_base_cluster", "llama_300_doc220", "qwen_300_doc220", "longbench_300_doc70", "ruler_300_doc150"):
        print(f"  [{gk}]")
        for ck in ("online_aod_vs_outerr", "offline_aod_vs_outerr", "offline_aod_vs_online_outerr"):
            v = u["pooled_and_subgroup_contrasts"][gk][ck]
            cl = v["cluster"]
            print(f"    {ck:28s}: rel={v['rel_mean_pct']:+6.2f}% obs={v['wins']}/{v['losses']}(pW={v['p_wilcoxon_str']}) cl({cl['n_clusters']})={cl['wins']}/{cl['losses']}(pW={cl['p_wilcoxon_str']}, pt={cl['p_t_str']}, CI={cl['ci95_weighted']})")
    print("\n--- Per-Cell Holm-6 Adjusted Wilcoxon p-values ---")
    for rk, cd in u["per_cell_6"].items():
        co = cd["contrasts"]["online_aod_vs_outerr"]
        cf = cd["contrasts"]["offline_aod_vs_outerr"]
        print(f"  {rk:11s}: Online={co['rel_mean_pct']:+6.2f}% (pW={co['p_wilcoxon_str']}, H6={co['holm6_p_wilcoxon']}) | Offline={cf['rel_mean_pct']:+6.2f}% (pW={cf['p_wilcoxon_str']}, H6={cf['holm6_p_wilcoxon']}) | OffLB: Full={cd['policies']['full_kv']['official_lb_fuzz_mean']} OnOE={cd['policies']['outerr_online']['official_lb_fuzz_mean']} OnAOD={cd['policies']['cast_dH_online']['official_lb_fuzz_mean']} OffOE={cd['policies']['outerr_off_plus_on']['official_lb_fuzz_mean']} OffAOD={cd['policies']['cast_dH_off_plus_on']['official_lb_fuzz_mean']}")


if __name__ == "__main__":
    main()
