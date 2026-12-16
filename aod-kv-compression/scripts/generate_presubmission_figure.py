#!/usr/bin/env python3
"""Generate Publication Figure 5: Strict-Cap 600-Prompt 2x2 Factorial & Fused Triton Dequantization.

Reads exclusively from `output/verification/presubmission_complete_audit.json`.
Outputs:
  - figures/fig5_presubmission_remediation.pdf
  - figures/fig5_presubmission_remediation.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
AUDIT = json.loads((ROOT / "output/verification/presubmission_complete_audit.json").read_text())

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.35), gridspec_kw={"width_ratios": [1.35, 1.05, 1.05]})
    fig.subplots_adjust(wspace=0.33, left=0.055, right=0.985, top=0.86, bottom=0.22)

    u = AUDIT["unified_2x2_600_audit"]
    cells = [
        ("llama8b_4k",  "Llama\n4K"),
        ("llama8b_8k",  "Llama\n8K"),
        ("llama8b_32k", "Llama\n32K"),
        ("qwen7b_4k",   "Qwen\n4K"),
        ("qwen7b_8k",   "Qwen\n8K"),
        ("qwen7b_32k",  "Qwen\n32K"),
    ]

    # --- Panel (a): Per-cell relative KL_47 change (Online vs Offline-Guided) ---
    ax = axes[0]
    x = np.arange(len(cells))
    w = 0.34
    on_vals = [u["per_cell_6"][k]["contrasts"]["online_aod_vs_outerr"]["rel_mean_pct"] for k, _ in cells]
    off_vals = [u["per_cell_6"][k]["contrasts"]["offline_aod_vs_outerr"]["rel_mean_pct"] for k, _ in cells]
    on_h6 = [float(u["per_cell_6"][k]["contrasts"]["online_aod_vs_outerr"]["holm6_p_wilcoxon"]) for k, _ in cells]
    off_h6 = [float(u["per_cell_6"][k]["contrasts"]["offline_aod_vs_outerr"]["holm6_p_wilcoxon"]) for k, _ in cells]

    b1 = ax.bar(x - w / 2 - 0.02, on_vals, width=w, color="#2563EB", alpha=0.88, edgecolor="#1E3A8A", linewidth=0.6, label="Online AOD vs. Online OutErr")
    b2 = ax.bar(x + w / 2 + 0.02, off_vals, width=w, color="#059669", alpha=0.88, edgecolor="#065F46", linewidth=0.6, label="Offline AOD vs. Offline OutErr")
    ax.axhline(0.0, color="#111827", linewidth=0.8)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    for b_idx, (bars, vals, h6s) in enumerate([(b1, on_vals, on_h6), (b2, off_vals, off_h6)]):
        for bar, v, p_adj in zip(bars, vals, h6s):
            star = "*" if p_adj < 0.05 else ""
            va = "top" if v < 0 else "bottom"
            dy = -1.4 if v < 0 else 1.2
            dx = -0.05 if (b_idx == 0 and v < 0) else (0.05 if (b_idx == 1 and v < 0) else 0.0)
            ax.text(
                bar.get_x() + bar.get_width() / 2 + dx,
                v + dy,
                f"{v:+.0f}%{star}",
                ha="center",
                va=va,
                fontsize=5.6,
                fontweight="bold" if star else "normal",
                color="#0F172A",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in cells])
    ax.set_ylim(-56, 30)
    ax.set_ylabel(r"Rel. $\Delta\mathrm{KL}_{47}$ (%, lower better)")
    ax.set_title("(a) Strict-Cap 2×2 Factorial (n=100/cell; *Holm-6 p<.05)", fontweight="bold", pad=6)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#CBD5E1")

    # --- Panel (b): Pooled 220-cluster 95% bootstrap CIs ---
    ax = axes[1]
    c_items = [
        ("Pooled (600)\nOnline",  u["pooled_and_subgroup_contrasts"]["all_600_doc220"]["online_aod_vs_outerr"], "#2563EB"),
        ("Pooled (600)\nOffline", u["pooled_and_subgroup_contrasts"]["all_600_doc220"]["offline_aod_vs_outerr"], "#059669"),
        ("Llama (300)\nOnline",   u["pooled_and_subgroup_contrasts"]["llama_300_doc220"]["online_aod_vs_outerr"], "#2563EB"),
        ("Llama (300)\nOffline",  u["pooled_and_subgroup_contrasts"]["llama_300_doc220"]["offline_aod_vs_outerr"], "#059669"),
        ("Qwen (300)\nOnline",    u["pooled_and_subgroup_contrasts"]["qwen_300_doc220"]["online_aod_vs_outerr"], "#2563EB"),
        ("Qwen (300)\nOffline",   u["pooled_and_subgroup_contrasts"]["qwen_300_doc220"]["offline_aod_vs_outerr"], "#059669"),
    ]
    y = np.arange(len(c_items))[::-1]
    ax.axvline(0.0, color="#DC2626", linestyle="--", linewidth=0.9, alpha=0.85)
    ax.grid(axis="x", linestyle=":", alpha=0.4)

    for yi, (lbl, obj, col) in zip(y, c_items):
        mean_d = obj["abs_diff_mean"] * 1000.0  # in milli-nats
        lo, hi = obj["cluster"]["ci95_weighted"]
        lo_m, hi_m = lo * 1000.0, hi * 1000.0
        ax.errorbar(
            mean_d, yi,
            xerr=[[mean_d - lo_m], [hi_m - mean_d]],
            fmt="o", color=col, ecolor=col, elinewidth=1.6, capsize=3.0, markersize=4.2,
        )
        ax.text(
            mean_d, yi + 0.22,
            f"{obj['rel_mean_pct']:+.2f}%",
            ha="center", va="bottom", fontsize=6.0, color=col, fontweight="bold",
        )

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for lbl, _, _ in c_items])
    ax.set_ylim(-0.6, 5.75)
    ax.set_xlim(-22.5, 5.0)
    ax.set_xlabel(r"Paired $\Delta\mathrm{KL}_{47}$ (milli-nats, 220-cl. 95% CI)")
    ax.set_title("(b) 220-Cluster Bootstrap 95% CIs", fontweight="bold", pad=6)

    # --- Panel (c): Triton vs PyTorch Group-32 Dequant Kernel Latency (Llama-3.1-8B) ---
    ax = axes[2]
    micro = AUDIT["triton_dequant_and_p7_audit"]["microbenchmark_llama8b"]
    labels_t = ["4K\nK-2b", "4K\nV-2b", "8K\nK-2b", "8K\nV-2b", "32K\nK-2b", "32K\nV-2b"]
    specs_t = [("L4096", "K_2bit"), ("L4096", "V_2bit"), ("L8192", "K_2bit"), ("L8192", "V_2bit"), ("L32768", "K_2bit"), ("L32768", "V_2bit")]
    pt_ms = []
    tri_ms = []
    spds = []
    for lk, ck in specs_t:
        rec = next(c for c in micro[lk] if c["label"] == ck)
        pt_ms.append(rec["est_model_pytorch_ms"])
        tri_ms.append(rec["est_model_triton_ms"])
        spds.append(rec["speedup"])

    xt = np.arange(len(labels_t))
    wt = 0.36
    ax.bar(xt - wt / 2, pt_ms, width=wt, color="#94A3B8", edgecolor="#475569", linewidth=0.6, label="PyTorch Unpack")
    bars_tri = ax.bar(xt + wt / 2, tri_ms, width=wt, color="#EA580C", edgecolor="#9A3412", linewidth=0.6, label="Triton Kernel (0.0 err)")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    for idx, (bar, sp, pm) in enumerate(zip(bars_tri, spds, pt_ms)):
        ax.text(
            xt[idx], max(pm, bar.get_height()) + 2.0,
            f"{sp:.1f}×", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#9A3412",
        )
    ax.set_xticks(xt)
    ax.set_xticklabels(labels_t)
    ax.set_ylim(0, 82)
    ax.set_ylabel("Est. 32-Layer Unpack (ms/tok)")
    ax.set_title("(c) Triton Group-32 Dequant (RTX 3090)", fontweight="bold", pad=6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CBD5E1")

    for ext in ("pdf", "png"):
        out_p = ROOT / f"figures/fig5_presubmission_remediation.{ext}"
        fig.savefig(out_p, dpi=220)
        print(f"Saved -> {out_p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
