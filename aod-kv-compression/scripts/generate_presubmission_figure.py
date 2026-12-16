#!/usr/bin/env python3
"""Generate Publication Figures for Primary 2x2 Factorial (Fig. 4) and Triton Systems Kernel (Fig. 6).

Separates inference-quality evidence (Fig. 4a-b) from systems/kernel microbenchmarks (Fig. 6a-b)
so each figure delivers a coherent scientific message.

Reads exclusively from deterministic audit JSONs computed from immutable raw archives:
  - `output/verification/final_consolidation_audit.json`
  - `output/verification/presubmission_complete_audit.json`

Outputs:
  - figures/fig4_factorial_quality.{pdf,png}
  - figures/fig6_triton_dequant.{pdf,png}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# Restrained, colorblind-safe, grayscale-legible palette matching generate_pub4_figures.py
C_DARK = "#2b2b2b"
C_MID = "#737373"
C_TEAL = "#1b7f64"
C_BLUE = "#1f5aa6"
C_ORANGE = "#d95f02"
C_RED = "#b2182b"
C_PURPLE = "#6a3d9a"
C_SLATE = "#64748b"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.4,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 240,
})


def make_fig4_factorial_quality(final_audit: dict, pre_audit: dict, out_dir: Path) -> None:
    """Coherent 2-panel primary inference-quality figure:
    (a) Per-cell strict-cap 2x2 factorial relative Delta KL_47 (n=100/cell, 0/600 cap violations)
    (b) Paired cluster-bootstrap 95% CIs across main effects, simple contrasts, interaction,
        passage-level clustering sensitivity, and model subgroups.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.85), gridspec_kw={"width_ratios": [1.18, 1.12]})
    fig.subplots_adjust(wspace=0.40, left=0.06, right=0.985, top=0.88, bottom=0.17)

    p1 = final_audit["p1_factorial_analysis"]
    u = pre_audit["unified_2x2_600_audit"]
    cells = [
        ("llama8b_4k",  "Llama\n4K"),
        ("llama8b_8k",  "Llama\n8K"),
        ("llama8b_32k", "Llama\n32K"),
        ("qwen7b_4k",   "Qwen\n4K"),
        ("qwen7b_8k",   "Qwen\n8K"),
        ("qwen7b_32k",  "Qwen\n32K"),
    ]

    # --- Panel (a): Per-cell relative KL_47 change ---
    ax = axes[0]
    x = np.arange(len(cells))
    w = 0.35
    on_vals = [p1["per_cell_6"][k]["online_aod_vs_outerr"]["rel_mean_pct"] for k, _ in cells]
    off_vals = [p1["per_cell_6"][k]["offline_aod_vs_outerr"]["rel_mean_pct"] for k, _ in cells]
    on_h6 = [float(p1["multiplicity_families"]["family_D_cells_online_m6"][k]["holm_p_wilcoxon"]) for k, _ in cells]
    off_h6 = [float(p1["multiplicity_families"]["family_D_cells_offline_m6"][k]["holm_p_wilcoxon"]) for k, _ in cells]

    b1 = ax.bar(
        x - w / 2 - 0.02, on_vals, width=w, color=C_BLUE, alpha=0.90,
        edgecolor=C_DARK, linewidth=0.6, hatch="///", label="Online AOD vs. Online OutErr",
    )
    b2 = ax.bar(
        x + w / 2 + 0.02, off_vals, width=w, color=C_TEAL, alpha=0.92,
        edgecolor=C_DARK, linewidth=0.6, label="Offline AOD vs. Offline OutErr",
    )
    ax.axhline(0.0, color=C_DARK, linewidth=0.85)
    ax.axvline(2.5, color="#999999", linestyle=":", linewidth=0.9)
    ax.grid(axis="y", linestyle=":", alpha=0.35)

    for b_idx, (bars, vals, h6s) in enumerate([(b1, on_vals, on_h6), (b2, off_vals, off_h6)]):
        for bar, v, p_adj in zip(bars, vals, h6s):
            star = "*" if p_adj < 0.05 else ""
            va = "top" if v < 0 else "bottom"
            dy = -1.3 if v < 0 else 1.2
            dx = -0.04 if (b_idx == 0 and v < 0) else (0.04 if (b_idx == 1 and v < 0) else 0.0)
            col_t = C_RED if v > 0 else "#0f172a"
            ax.text(
                bar.get_x() + bar.get_width() / 2 + dx,
                v + dy,
                f"{v:+.1f}%{star}",
                ha="center", va=va, fontsize=6.1,
                fontweight="bold" if (star or v > 0) else "normal",
                color=col_t,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in cells])
    ax.set_ylim(-51, 29)
    ax.set_ylabel(r"Relative $\Delta\mathrm{KL}_{47}$ (%, lower favors AOD)")
    ax.set_title("(a) Per-Cell Strict-Cap 2×2 Factorial (n=100/cell; *Holm-6 p<.05)", pad=7)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, edgecolor="#cccccc")

    # --- Panel (b): Complete Factorial & Subgroup Cluster-Bootstrap 95% CIs ---
    ax = axes[1]
    d220 = p1["by_clustering_granularity"]["doc_220"]
    p217 = p1["by_clustering_granularity"]["passage_217_exact_sha256"]
    b117 = p1["by_clustering_granularity"]["base_117_exact_sha256"]
    sg = p1["subgroups"]

    # Ordered top-to-bottom: Factorial effects, simple contrasts & clustering checks, model subgroups
    c_items = [
        ("Obj. Main Effect (220 cl.)",     d220["objective_main_effect"],          C_TEAL,   True,  "s"),
        ("Online Simple (220 cl.)",        d220["online_aod_vs_outerr"],           C_BLUE,   True,  "o"),
        ("Offline Simple (220 cl.)",       d220["offline_aod_vs_outerr"],          C_TEAL,   True,  "o"),
        ("Offline Simple (219 pass.)",     p1["by_clustering_granularity"]["passage_219"]["offline_aod_vs_outerr"], C_MID, False, "D"),
        ("Offline Simple (217 pass.)",     p217["offline_aod_vs_outerr"],          C_MID,    False, "v"),
        ("Offline Simple (117 base)",      b117["offline_aod_vs_outerr"],          C_MID,    False, "^"),
        ("Prof. Main Effect (220 cl.)",    d220["profiling_main_effect"],          C_SLATE,  False, "s"),
        ("Interaction I (220 cl.)",        d220["interaction_I"],                  C_PURPLE, False, "s"),
        ("Llama-3.1-8B Online (300)",      sg["llama_300_doc220"]["online_aod_vs_outerr"],  C_BLUE,   False, "o"),
        ("Llama-3.1-8B Offline (300)",     sg["llama_300_doc220"]["offline_aod_vs_outerr"], C_TEAL,   False, "o"),
        ("Qwen2.5-7B Online (300)",        sg["qwen_300_doc220"]["online_aod_vs_outerr"],   C_ORANGE, False, "o"),
        ("Qwen2.5-7B Offline (300)",       sg["qwen_300_doc220"]["offline_aod_vs_outerr"],  C_RED,    False, "o"),
    ]
    y = np.arange(len(c_items))[::-1]
    ax.axvline(0.0, color=C_RED, linestyle="--", linewidth=0.95, alpha=0.85)
    ax.axhline(3.5, color="#bbbbbb", linestyle=":", linewidth=0.8)
    ax.axhline(5.5, color="#bbbbbb", linestyle=":", linewidth=0.8)
    ax.grid(axis="x", linestyle=":", alpha=0.35)

    for yi, (lbl, obj, col, is_bold, mk) in zip(y, c_items):
        mean_m = obj["abs_diff_mean"] * 1000.0
        lo, hi = obj["cluster"]["ci95_weighted"]
        lo_m, hi_m = lo * 1000.0, hi * 1000.0
        ax.errorbar(
            mean_m, yi,
            xerr=[[max(0.0, mean_m - lo_m)], [max(0.0, hi_m - mean_m)]],
            fmt=mk, color=col, ecolor=col,
            elinewidth=1.65 if is_bold else 1.25,
            capsize=2.6, markersize=4.4 if is_bold else 3.7,
            markeredgecolor=C_DARK, markeredgewidth=0.45, zorder=4,
        )
        # Right-aligned margin column prevents any overlap with x=0 line or CI whiskers
        rel_str = f"{obj['rel_mean_pct']:+.1f}%"
        ax.text(
            10.2, yi, rel_str, ha="right", va="center", fontsize=6.1,
            color=col, fontweight="bold" if is_bold else "normal",
        )

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in c_items], fontsize=6.7)
    for tick, r in zip(ax.get_yticklabels(), c_items):
        if r[3]:
            tick.set_fontweight("bold")
    ax.set_ylim(-0.65, len(c_items) - 0.35)
    ax.set_xlim(-22.0, 10.8)
    ax.set_xlabel(r"Paired $\Delta\mathrm{KL}_{47}$ (milli-nats, Obs.-Weighted Cluster 95% CI)")
    ax.set_title("(b) Factorial Main Effects, Interaction & Subgroup CIs", pad=7)

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_p = out_dir / f"fig4_factorial_quality.{ext}"
        fig.savefig(out_p, dpi=240, bbox_inches="tight")
        print(f"Saved -> {out_p}")
    plt.close(fig)


def make_fig6_triton_dequant(pre_audit: dict, out_dir: Path) -> None:
    """Dedicated Systems Figure for the Triton Group-32 Unpacking Kernel:
    (a) Isolated unpacking microbenchmark on Llama-3.1-8B (0.0 bitwise parity)
    (b) Clean end-to-end batch-one decode TPOT & dequant_ms (Full-KV vs PyTorch vs Triton)
    """
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.45), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.subplots_adjust(wspace=0.28, left=0.06, right=0.985, top=0.86, bottom=0.19)

    # --- Panel (a): Isolated microbenchmark ---
    ax = axes[0]
    micro = pre_audit["triton_dequant_and_p7_audit"]["microbenchmark_llama8b"]
    labels_t = ["4K\nK-2b", "4K\nV-2b", "8K\nK-2b", "8K\nV-2b", "32K\nK-2b", "32K\nV-2b"]
    specs_t = [
        ("L4096", "K_2bit"), ("L4096", "V_2bit"),
        ("L8192", "K_2bit"), ("L8192", "V_2bit"),
        ("L32768", "K_2bit"), ("L32768", "V_2bit"),
    ]
    pt_ms, tri_ms, spds = [], [], []
    for lk, ck in specs_t:
        rec = next(c for c in micro[lk] if c["label"] == ck)
        pt_ms.append(rec["est_model_pytorch_ms"])
        tri_ms.append(rec["est_model_triton_ms"])
        spds.append(rec["speedup"])

    xt = np.arange(len(labels_t))
    wt = 0.36
    ax.bar(xt - wt / 2, pt_ms, width=wt, color="#94a3b8", edgecolor=C_DARK, linewidth=0.6, hatch="///", label="PyTorch Unpack")
    bars_tri = ax.bar(xt + wt / 2, tri_ms, width=wt, color=C_ORANGE, edgecolor=C_DARK, linewidth=0.6, label="Triton Kernel (0.0 bitwise err)")
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    for idx, (bar, sp, pm) in enumerate(zip(bars_tri, spds, pt_ms)):
        ax.text(
            xt[idx], max(pm, bar.get_height()) + 2.0,
            f"{sp:.1f}×", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#9a3412",
        )
    ax.set_xticks(xt)
    ax.set_xticklabels(labels_t)
    ax.set_ylim(0, 82)
    ax.set_ylabel("Est. 32-Layer Unpack (ms / tok)")
    ax.set_title("(a) Isolated Group-32 Unpacking Microbenchmark (Llama-8B)", pad=7)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cccccc")

    # --- Panel (b): Clean End-to-End Batch-1 Decode TPOT (Full-KV vs PyTorch vs Triton) ---
    ax = axes[1]
    p7 = pre_audit["triton_dequant_and_p7_audit"]["end_to_end_triton_p7"]
    cfgs = [
        ("Qwen\n4K", "qwen7b_4k"),
        ("Qwen\n32K", "qwen7b_32k"),
        ("Llama\n4K", "llama8b_4k"),
        ("Llama\n32K", "llama8b_32k"),
    ]
    xc = np.arange(len(cfgs))
    wc = 0.25
    fk_t = [p7[k]["full_kv"]["tpot_ms"] for _, k in cfgs]
    pt_t = [p7[k]["alloc_cast_online_vectorized"]["pytorch_tpot_ms"] for _, k in cfgs]
    pt_d = [p7[k]["alloc_cast_online_vectorized"]["pytorch_dequant_ms"] for _, k in cfgs]
    tr_t = [p7[k]["alloc_cast_online_vectorized"]["tpot_ms"] for _, k in cfgs]
    tr_d = [p7[k]["alloc_cast_online_vectorized"]["dequant_ms"] for _, k in cfgs]
    spd_t = [p7[k]["alloc_cast_online_vectorized"]["tpot_speedup_vs_pytorch"] for _, k in cfgs]
    rat_f = [p7[k]["alloc_cast_online_vectorized"]["same_session_b1_ratio"] for _, k in cfgs]

    ax.bar(xc - wc, fk_t, wc, color=C_MID, edgecolor=C_DARK, lw=0.6, label="Full-KV (BF16)")
    ax.bar(xc, [t - d for t, d in zip(pt_t, pt_d)], wc, color="#cbd5e1", edgecolor=C_DARK, lw=0.5, label="PyTorch Compute+Attn")
    ax.bar(xc, pt_d, wc, bottom=[t - d for t, d in zip(pt_t, pt_d)], color=C_BLUE, edgecolor=C_DARK, lw=0.5, hatch="///", label="PyTorch Unpack")
    ax.bar(xc + wc, [t - d for t, d in zip(tr_t, tr_d)], wc, color="#fed7aa", edgecolor=C_DARK, lw=0.5, label="Triton Compute+Attn")
    ax.bar(xc + wc, tr_d, wc, bottom=[t - d for t, d in zip(tr_t, tr_d)], color=C_ORANGE, edgecolor=C_DARK, lw=0.5, label="Triton Unpack (Native GQA)")
    ax.grid(axis="y", linestyle=":", alpha=0.35)

    for i in range(len(cfgs)):
        ax.text(
            xc[i] + wc + 0.05, tr_t[i] + 4.0,
            f"{spd_t[i]:.2f}×\n({rat_f[i]:.2f}× FK)",
            ha="center", va="bottom", fontsize=5.9, fontweight="bold", color="#9a3412",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88),
        )

    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for lbl, _ in cfgs])
    ax.set_xlim(-0.55, 3.65)
    ax.set_ylim(0, 245)
    ax.set_ylabel("Measured Batch-1 Decode TPOT (ms / tok)")
    ax.set_title("(b) End-to-End Batch-1 Decode TPOT (PyTorch → Triton vs. Full-KV)", pad=7)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=6.2, ncol=2)

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_p = out_dir / f"fig6_triton_dequant.{ext}"
        fig.savefig(out_p, dpi=240, bbox_inches="tight")
        print(f"Saved -> {out_p}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 4 (Factorial Quality) and Figure 6 (Triton Systems).")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()

    final_audit = json.loads((ROOT / "output/verification/final_consolidation_audit.json").read_text())
    pre_audit = json.loads((ROOT / "output/verification/presubmission_complete_audit.json").read_text())

    make_fig4_factorial_quality(final_audit, pre_audit, args.out_dir)
    make_fig6_triton_dequant(pre_audit, args.out_dir)


if __name__ == "__main__":
    main()
