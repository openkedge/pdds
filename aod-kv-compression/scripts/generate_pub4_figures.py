#!/usr/bin/env python3
"""Publication Pass 4: Generate all main and appendix figures directly from immutable
archived JSON artifacts using 47-token post-compression KL, strict binary MiB/GiB units,
neutral scientific terminology, and grayscale-legible styling.

Main Figures:
  1. figures/fig1_hidden_mass.{pdf,png}         — Hidden partition mass & horizon sweep (3 panels)
  2. figures/fig3_streaming_stability.{pdf,png} — Single-seal streaming stability (3 panels)
  3. figures/fig_protocol_timeline.{pdf,png}    — Exact 0-based causal evaluation timeline diagram
  4. figures/fig2_aod_efficacy.{pdf,png}        — Primary matched-budget 47-token comparison:
                                                  (a) mean KL, (b) full paired distribution (no outlier
                                                  suppression), (c) cluster-aware 95% CIs & heterogeneity
  5. figures/fig4_memory_runtime.{pdf,png}      — Physical memory (MiB), batch-1 TPOT decomposition,
                                                  and estimated capacity vs. measured batch-1 rate (Online AOD)

Appendix Figures:
  A1. figures/app_fig1_sensitivity.{pdf,png}           — Precision-isolated CUDA Layer-0 sensitivity sweep
  A2. figures/app_fig2_baselines_protection.{pdf,png}  — 10-way protection, 32K baselines (P6 labels), knapsack/GiB
  A3. figures/app_fig3_attribution_and_proj.{pdf,png}  — 4K component attribution & linear projected aggregate throughput
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
P3 = ROOT / "output/pass3"
P2 = ROOT / "output/pass2"
ATLAS = ROOT / "output/atlas"
VERIF = ROOT / "output/verification"
FIGS = ROOT / "figures"

SCALE_47 = 48.0 / 47.0

# Restrained, colorblind-safe, luminance-distinct palette (legible in grayscale)
C_DARK = "#2b2b2b"
C_MID = "#737373"
C_LIGHT = "#d9d9d9"
C_TEAL = "#1b7f64"      # Primary AOD (medium-dark luminance)
C_BLUE = "#1f5aa6"      # Secondary / Llama (dark luminance)
C_SKY = "#74add1"       # Current-Output control (medium-light luminance)
C_ORANGE = "#d95f02"    # Qwen / Stress test (medium luminance)
C_GOLD = "#e6ab02"      # Non-outlier / highlight (light luminance)
C_RED = "#b2182b"       # Adverse / slowdown highlight
C_PURPLE = "#7570b3"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.1,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 7.0,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 240,
})


def _load(p: Path) -> dict:
    return json.loads(p.read_text())


def _save(fig: plt.Figure, stem: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.{{pdf,png}}")


# =============================================================================
# Figure 1: Hidden Historical Partition Mass and Continuation Error (3 Panels)
# =============================================================================

def make_fig1_hidden_mass() -> None:
    cp_05 = _load(ATLAS / "central_prediction_qwen05b.json")
    cp_q7 = _load(ATLAS / "central_prediction_qwen7b_4k.json")
    cp_l8 = _load(ATLAS / "central_prediction_llama8b_4k.json")
    p3_q32 = _load(P3 / "p1_p3_p4_qwen7b_32768.json")
    p3_l32 = _load(P3 / "p1_p3_p4_llama8b_32768.json")

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.45))

    # Panel (a): Zero-output-error pure partition-mass shifts
    ax = axes[0]
    models = ["Qwen2.5-0.5B\n(1K)", "Qwen2.5-7B\n(4K)", "Llama-3.1-8B\n(4K)"]
    e_vals, suf_vals, suf_p95 = [], [], []
    for ds in (cp_05, cp_q7, cp_l8):
        pm = [r for r in ds["records"] if r["method"].startswith("pure_mass_shift")]
        e_vals.append(float(np.mean([r["hist_only_out_err_mean"] for r in pm])))
        suf_vals.append(float(np.mean([r["actual_suffix_err_mean"] for r in pm])))
        suf_p95.append(float(np.mean([r["actual_suffix_err_p95"] for r in pm])))

    x = np.arange(len(models))
    w = 0.27
    b1 = ax.bar(x - w, e_vals, w, label=r"Static error $e$ ($H=0$)", color=C_LIGHT, edgecolor=C_DARK, lw=0.6)
    b2 = ax.bar(x, suf_vals, w, label="Continuation error (mean)", color=C_TEAL, edgecolor=C_DARK, lw=0.6, hatch="///")
    b3 = ax.bar(x + w, suf_p95, w, label="Continuation error (p95)", color=C_BLUE, edgecolor=C_DARK, lw=0.6)
    for bar, val in zip(b2, suf_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.035, f"{val:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    for bar, val in zip(b3, suf_p95):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.035, f"{val:.2f}", ha="center", va="bottom", fontsize=6.9)
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, 0.025, "0.00", ha="center", va="bottom", fontsize=6.8, color="#444444")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Mean Attention Output Error ($\\ell_2$)")
    ax.set_ylim(0, max(suf_p95) * 1.25)
    ax.set_title("(a) Zero-Static-Error Pure Mass Shifts")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.6)

    # Panel (b): Spearman rank correlation predicting realized post-append error
    ax = axes[1]
    q7_calm = [r for r in cp_q7["records"] if (not r["method"].startswith("pure_mass_shift")) and r["layer_idx"] not in (0, 27)]
    y_q7c = np.array([r["actual_suffix_err_mean"] for r in q7_calm])
    rho_q7c = {
        "e": float(stats.spearmanr([r["hist_only_out_err_mean"] for r in q7_calm], y_q7c).statistic),
        "lse": float(stats.spearmanr([r["lse_err_mean"] for r in q7_calm], y_q7c).statistic),
        "tau": float(stats.spearmanr([r["thompson_tau_mean"] for r in q7_calm], y_q7c).statistic),
        "dH": float(stats.spearmanr([r["dH_mean"] for r in q7_calm], y_q7c).statistic),
    }
    pred_labels = ["Static $e$\n($H=0$)", r"$|\Delta\log D|$", r"Thompson $\tau$", r"AOD $d_H$"]
    keys = ["hist_only_out_err_mean", "lse_err_mean", "thompson_tau_mean", "dH_mean"]
    rhos_l8 = [cp_l8["summary_compressed_only"]["predictors"][k]["point"]["spearman_rho"] for k in keys]
    rhos_q7all = [cp_q7["summary_compressed_only"]["predictors"][k]["point"]["spearman_rho"] for k in keys]
    rhos_q7calm = [rho_q7c["e"], rho_q7c["lse"], rho_q7c["tau"], rho_q7c["dH"]]

    x = np.arange(len(pred_labels))
    w = 0.26
    ax.bar(x - w, rhos_q7all, w, label="Qwen7B 4K (all layers)", color=C_ORANGE, edgecolor=C_DARK, lw=0.5, hatch="///")
    ax.bar(x, rhos_q7calm, w, label="Qwen7B 4K (non-outlier)", color=C_GOLD, edgecolor=C_DARK, lw=0.5)
    ax.bar(x + w, rhos_l8, w, label="Llama8B 4K (all layers)", color=C_BLUE, edgecolor=C_DARK, lw=0.5)
    for i, (v1, v2, v3) in enumerate(zip(rhos_q7all, rhos_q7calm, rhos_l8)):
        if i == 3:
            ax.text(i - w, v1 + 0.015, f"{v1:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
            ax.text(i, v2 + 0.015, f"{v2:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
            ax.text(i + w, v3 + 0.015, f"{v3:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(pred_labels)
    ax.set_ylabel(r"Spearman $\rho$ with Continuation Error")
    ax.set_ylim(0, 1.07)
    ax.set_title("(b) Predicting Realized Continuation Error")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.6)

    # Panel (c): Horizon sweep H=0 -> H>=32 at 32K (25% B)
    ax = axes[2]
    hs = ["0", "32", "128", "256", "512", "2048", "inf"]
    h_labs = ["0\n(Static)", "32", "128", "256", "512", "2K", r"$\infty$"]
    q_lse = [p3_q32["p3_horizon_sweep_25pct"][h]["test_lse_err_mean"] for h in hs]
    l_lse = [p3_l32["p3_horizon_sweep_25pct"][h]["test_lse_err_mean"] for h in hs]
    q_dh = [p3_q32["p3_horizon_sweep_25pct"][h]["test_dH_256_mean"] for h in hs]
    l_dh = [p3_l32["p3_horizon_sweep_25pct"][h]["test_dH_256_mean"] for h in hs]

    xh = np.arange(len(hs))
    ax.plot(xh, [100.0 * v / q_lse[0] for v in q_lse], "o-", color=C_ORANGE, lw=1.8, ms=4.6, label="Qwen7B 32K log-mass err")
    ax.plot(xh, [100.0 * v / l_lse[0] for v in l_lse], "s-", color=C_BLUE, lw=1.8, ms=4.6, label="Llama8B 32K log-mass err")
    ax.plot(xh, [100.0 * v / q_dh[0] for v in q_dh], "^--", color=C_ORANGE, lw=1.35, ms=4.2, label=r"Qwen7B 32K AOD $d_H$")
    ax.plot(xh, [100.0 * v / l_dh[0] for v in l_dh], "D:", color=C_BLUE, lw=1.35, ms=3.8, label=r"Llama8B 32K AOD $d_H$")
    ax.axhline(100.0, color="#555555", ls=":", lw=0.8)
    ax.set_xticks(xh)
    ax.set_xticklabels(h_labs)
    ax.set_xlabel("Allocation Horizon $H$ (Exact DP, 25% Bytes)")
    ax.set_ylabel("Held-Out Error (% of $H=0$ Baseline)")
    ax.set_ylim(74, 105)
    ax.set_title("(c) Horizon Transition at 32K (25% Bytes)")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.48), frameon=True, framealpha=0.95, fontsize=6.4)

    fig.tight_layout()
    _save(fig, "fig1_hidden_mass")


# =============================================================================
# NEW Figure: Concise Causal Token-Index Evaluation Timeline (P4)
# =============================================================================

def make_fig_protocol_timeline() -> None:
    fig, ax = plt.subplots(figsize=(11.2, 2.05))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 10)
    ax.axis("off")

    y0, h = 4.2, 2.7
    segments = [
        (1.0, 35.0, "#d0e7df", C_TEAL, "Sealed Historical KV Cache\n$[0,\\; N-113]$ ($T_{\\mathrm{hist}}=N-112$)", "Packed 2/4/8-bit + sparse BF16"),
        (36.0, 20.0, "#d6e6f4", C_BLUE, "Exact BF16 Calibration Tail\n$[N-112,\\; N-49]$ ($W_{\\mathrm{tail}}=64$)", "Causal queries $Q_{\\mathrm{cal}}$; unsealed"),
        (58.5, 22.5, "#fde3cf", C_ORANGE, "Held-Out Continuation Suffix\n$[N-48,\\; N-1]$ ($S=48$)", "47 post-comp. KL preds (idx 0 shared)"),
        (81.5, 17.5, "#eaeaea", C_DARK, "Free-Running Decode\n$[N,\\; N+G-1]$ ($G=24$–$128$)", "Greedy task score after tail restore"),
    ]

    for x0, w, fc, ec, title, sub in segments:
        box = mpatches.FancyBboxPatch(
            (x0, y0), w, h,
            boxstyle="round,pad=0.18,rounding_size=0.35",
            facecolor=fc, edgecolor=ec, linewidth=1.35,
        )
        ax.add_patch(box)
        ax.text(x0 + w / 2, y0 + h * 0.62, title, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#111111")
        ax.text(x0 + w / 2, y0 + h * 0.19, sub, ha="center", va="center", fontsize=6.7, color="#333333")

    # Prominent Compression Boundary vertical divider between N-49 and N-48
    xb = 57.25
    ax.plot([xb, xb], [2.2, 8.7], color=C_RED, ls="--", lw=1.9)
    ax.text(xb, 9.25, "Compression Boundary\n(seals $[0, N-113]$ after token $N-49$)", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=C_RED,
            bbox=dict(boxstyle="round,pad=0.22", fc="#fff5f5", ec=C_RED, lw=0.8))

    # Top prefix bracket
    ax.annotate("", xy=(1.0, 7.65), xytext=(56.0, 7.65),
                arrowprops=dict(arrowstyle="<->", color="#333333", lw=0.95))
    ax.text(28.5, 8.25, r"Prefill Prefix $L_{\mathrm{pre}} = N - 48$ (no access to suffix $[N-48, N-1]$)",
            ha="center", va="center", fontsize=7.2, color="#222222")

    # Bottom alignment callout for 47 vs 48 predictions
    ax.annotate("", xy=(58.7, 3.45), xytext=(80.8, 3.45),
                arrowprops=dict(arrowstyle="<->", color=C_ORANGE, lw=0.95))
    ax.text(74.5, 1.95,
            "Index 0 ($N{-}49\\to N{-}48$): shared prefill logit ($\\mathrm{KL}_0\\equiv 0$).\n"
            "Indices 1–47 ($[N{-}48,N{-}2]\\to[N{-}47,N{-}1]$): 47 post-compression preds.",
            ha="center", va="center", fontsize=6.6, color="#333333")

    # Causal arrow curving cleanly BELOW boxes showing Q_cal attends strictly to [0, N-113]
    ax.annotate("", xy=(26.0, 3.85), xytext=(46.0, 3.85),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.05, connectionstyle="arc3,rad=-0.20"))
    ax.text(36.0, 2.05, r"$Q_{\mathrm{cal}}$ profiles $[0,N{-}113]$ causally",
            ha="center", va="center", fontsize=6.7, color=C_BLUE)

    fig.tight_layout(pad=0.2)
    _save(fig, "fig_protocol_timeline")


# =============================================================================
# Redesigned Primary Results Figure: 47-Token Matched-Budget Comparison (P6)
# =============================================================================

def make_fig2_aod_efficacy() -> None:
    audit4 = _load(VERIF / "pub4_complete_audit.json")["inference_47_token_audit"]
    run_specs = [
        ("Qwen7B\n4K", "qwen7b_4k", "p5_quality_qwen7b_4096_b25.json"),
        ("Qwen7B\n8K", "qwen7b_8k", "p5_quality_qwen7b_8192_b25.json"),
        ("Qwen7B\n32K", "qwen7b_32k", "p5_quality_qwen7b_32768_b25.json"),
        ("Llama8B\n4K", "llama8b_4k", "p5_quality_llama8b_4096_b25.json"),
        ("Llama8B\n8K", "llama8b_8k", "p5_quality_llama8b_8192_b25.json"),
        ("Llama8B\n32K", "llama8b_32k", "p5_quality_llama8b_32768_b25.json"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.95), gridspec_kw={"width_ratios": [1.08, 1.15, 1.07]})

    # Panel (a): Matched-Budget Mean 47-Token Held-Out KL (Online Current-Out vs Online AOD)
    ax = axes[0]
    x = np.arange(len(run_specs))
    w = 0.36
    oe_means = [audit4["per_cell_47"][rk]["aod_vs_oe_47"]["mean_b"] for _, rk, _ in run_specs]
    aod_means = [audit4["per_cell_47"][rk]["aod_vs_oe_47"]["mean_a"] for _, rk, _ in run_specs]
    rels = [audit4["per_cell_47"][rk]["aod_vs_oe_47"]["rel_mean_pct"] for _, rk, _ in run_specs]

    ax.bar(x - w / 2, oe_means, w, label="Current-Output (Online)", color=C_SKY, edgecolor=C_DARK, lw=0.6, hatch="///")
    bars_a = ax.bar(x + w / 2, aod_means, w, label="AOD-Guided (Online)", color=C_TEAL, edgecolor=C_DARK, lw=0.6)
    ax.axvline(2.5, color="#888888", ls=":", lw=0.9)
    for i, (bar, rel) in enumerate(zip(bars_a, rels)):
        top = max(oe_means[i], aod_means[i])
        col = C_RED if rel > 0 else "#0d5c45"
        ax.text(x[i], top + 0.0022, f"{rel:+.1f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _, _ in run_specs], fontsize=7.1)
    ax.set_ylabel("Mean 47-Token Held-Out KL (nats)")
    ax.set_ylim(0, 0.098)
    ax.set_title("(a) Matched-Budget Mean KL (25% Cap)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.7)

    # Panel (b): Full Paired Per-Prompt Improvement Distribution (symlog — ZERO outlier suppression!)
    ax = axes[1]
    rng = np.random.default_rng(20261214)
    diffs_by_cell = []
    wl_labels = []
    for _, rk, fn in run_specs:
        raw = _load(P3 / fn)["per_prompt"]
        d47 = np.array([
            (p["policies"]["alloc_cast_dH_256"]["next_token_kl"] - p["policies"]["alloc_current_output_error"]["next_token_kl"]) * SCALE_47
            for p in raw
        ], dtype=np.float64)
        diffs_by_cell.append(d47)
        st = audit4["per_cell_47"][rk]["aod_vs_oe_47"]
        wl_labels.append(f"{st['wins']}/{st['losses']}")

    ax.axhline(0.0, color=C_DARK, lw=0.95, ls="-")
    ax.axvline(2.5, color="#888888", ls=":", lw=0.9)
    for i, d47 in enumerate(diffs_by_cell):
        jitter = rng.uniform(-0.22, 0.22, size=d47.size)
        col_pt = C_ORANGE if i < 3 else C_BLUE
        ax.scatter(np.full_like(d47, i) + jitter, d47, s=7.5, color=col_pt, alpha=0.38, edgecolors="none", zorder=2)
        q25, med, q75 = np.percentile(d47, [25, 50, 75])
        ax.plot([i, i], [q25, q75], color=C_DARK, lw=2.3, zorder=3)
        ax.scatter([i], [med], marker="D", s=24, color="white", edgecolor=C_DARK, lw=1.1, zorder=4)
        ax.scatter([i], [float(np.mean(d47))], marker="_", s=110, color=C_RED, lw=1.7, zorder=5)

    ax.set_yscale("symlog", linthresh=0.01, linscale=0.9)
    ax.set_ylim(-0.65, 0.72)
    ax.set_yticks([-0.5, -0.1, -0.02, -0.005, 0.0, 0.005, 0.02, 0.1, 0.5])
    ax.set_yticklabels(["−0.5", "−0.1", "−.02", "−.005", "0", "+.005", "+.02", "+0.1", "+0.5"], fontsize=6.7)
    for i, wl in enumerate(wl_labels):
        ax.text(i, 0.44, wl, ha="center", va="bottom", fontsize=6.4, color="#333333",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#cccccc", lw=0.5, alpha=0.9))
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _, _ in run_specs], fontsize=7.1)
    ax.set_ylabel(r"Paired $\Delta\mathrm{KL}_{47}$ (AOD $-$ Curr.-Out, symlog)")
    ax.set_title("(b) Paired Prompt Distribution (All Points)")
    # Custom concise legend
    h_med = plt.Line2D([], [], marker="D", ls="none", ms=4.5, mfc="white", mec=C_DARK, label="Median & IQR")
    h_mean = plt.Line2D([], [], marker="_", ls="none", ms=7.0, mew=1.6, color=C_RED, label="Mean (all pts)")
    ax.legend(handles=[h_med, h_mean], loc="lower right", frameon=True, framealpha=0.95, fontsize=6.4)
    ax.text(0.02, 0.03, "Negative favors AOD (W/L shown at top)", transform=ax.transAxes, fontsize=6.2, style="italic", color="#444444")

    # Panel (c): Cluster-Aware & Subgroup 95% Bootstrap CIs (47-token nats)
    ax = axes[2]
    c47 = audit4["contrasts_47"]
    pc47 = audit4["per_cell_47"]
    forest_rows = [
        ("Pooled (180 doc cl.)", c47["aod_vs_oe_180cl"]["abs_diff_mean"], c47["aod_vs_oe_180cl"]["cluster"]["ci95_weighted"], True, C_TEAL),
        ("179 exact passages", c47["aod_vs_oe_179cl"]["abs_diff_mean"], c47["aod_vs_oe_179cl"]["cluster"]["ci95_weighted"], False, C_MID),
        ("100 base clusters", c47["aod_vs_oe_tmpl"]["abs_diff_mean"], c47["aod_vs_oe_tmpl"]["cluster"]["ci95_weighted"], False, C_MID),
        ("Llama-3.1-8B (180 cl.)", c47["llama_pooled"]["abs_diff_mean"], c47["llama_pooled"]["cluster"]["ci95_weighted"], True, C_BLUE),
        ("Qwen2.5-7B (180 cl.)", c47["qwen_pooled"]["abs_diff_mean"], c47["qwen_pooled"]["cluster"]["ci95_weighted"], True, C_ORANGE),
        ("Llama 4K (n=100)", pc47["llama8b_4k"]["aod_vs_oe_47"]["abs_diff_mean"], pc47["llama8b_4k"]["aod_vs_oe_47"]["obs_ci95"], False, C_BLUE),
        ("Llama 8K (n=100)", pc47["llama8b_8k"]["aod_vs_oe_47"]["abs_diff_mean"], pc47["llama8b_8k"]["aod_vs_oe_47"]["obs_ci95"], False, C_BLUE),
        ("Llama 32K (n=30)", pc47["llama8b_32k"]["aod_vs_oe_47"]["abs_diff_mean"], pc47["llama8b_32k"]["aod_vs_oe_47"]["obs_ci95"], False, C_BLUE),
        ("Qwen 4K (n=100)", pc47["qwen7b_4k"]["aod_vs_oe_47"]["abs_diff_mean"], pc47["qwen7b_4k"]["aod_vs_oe_47"]["obs_ci95"], False, C_ORANGE),
        ("Qwen 8K (n=100)", pc47["qwen7b_8k"]["aod_vs_oe_47"]["abs_diff_mean"], pc47["qwen7b_8k"]["aod_vs_oe_47"]["obs_ci95"], False, C_ORANGE),
        ("Qwen 32K (n=30)", pc47["qwen7b_32k"]["aod_vs_oe_47"]["abs_diff_mean"], pc47["qwen7b_32k"]["aod_vs_oe_47"]["obs_ci95"], False, C_RED),
    ]
    ys = np.arange(len(forest_rows))[::-1]
    ax.axvline(0.0, color=C_DARK, ls="--", lw=0.95)
    ax.axhline(5.5, color="#bbbbbb", ls=":", lw=0.8)
    for y_pos, (lab, est, ci, bold, col) in zip(ys, forest_rows):
        ax.plot([ci[0], ci[1]], [y_pos, y_pos], color=col, lw=1.8 if bold else 1.25)
        ax.plot([ci[0], ci[0]], [y_pos - 0.14, y_pos + 0.14], color=col, lw=1.1)
        ax.plot([ci[1], ci[1]], [y_pos - 0.14, y_pos + 0.14], color=col, lw=1.1)
        mk = "s" if bold else "o"
        ax.scatter([est], [y_pos], marker=mk, s=26 if bold else 18, color=col, edgecolor=C_DARK, lw=0.5, zorder=4)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in forest_rows], fontsize=6.7)
    for tick, r in zip(ax.get_yticklabels(), forest_rows):
        if r[3]:
            tick.set_fontweight("bold")
    ax.set_xlabel(r"Mean $\Delta\mathrm{KL}_{47}$ & 95% Bootstrap CI (nats)")
    ax.set_xlim(-0.036, 0.049)
    ax.set_title("(c) Cluster-Aware Uncertainty & Heterogeneity")

    fig.tight_layout()
    _save(fig, "fig2_aod_efficacy")


# =============================================================================
# Figure 3: Single-Seal Streaming Stability (3 Panels)
# =============================================================================

def make_fig3_streaming() -> None:
    PRE = ROOT / "output/presubmission"
    # Matched-byte common-reference control runs (25.1-25.4% B)
    m_q8 = _load(PRE / "p6_streaming_matched_qwen7b_4x2048.json")
    m_q32 = _load(PRE / "p6_streaming_matched_qwen7b_8x4096.json")
    m_l8 = _load(PRE / "p6_streaming_matched_llama8b_4x2048.json")
    m_l32 = _load(PRE / "p6_streaming_matched_llama8b_8x4096.json")
    # Original stress-test runs (for 2-bit stress EM & OutErr tau trajectory)
    q8 = _load(P3 / "p6_streaming_qwen7b_4x2048.json")
    q32 = _load(P3 / "p6_streaming_qwen7b_8x4096.json")
    l8 = _load(P3 / "p6_streaming_llama8b_4x2048.json")
    l32 = _load(P3 / "p6_streaming_llama8b_8x4096.json")

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.45))
    m_streams = [("Qwen7B\n4×2K", m_q8, q8), ("Qwen7B\n8×4K", m_q32, q32),
                 ("Llama8B\n4×2K", m_l8, l8), ("Llama8B\n8×4K", m_l32, l32)]
    x = np.arange(len(m_streams))
    w = 0.34

    # Panel (a): Common-reference matched-byte final-step KL vs Full-KV (log scale)
    ax = axes[0]
    kl_aod = [s[1]["policies"]["streaming_single_seal_cast"]["final_step_kl_vs_full"] for s in m_streams]
    kl_mr = [s[1]["policies"]["matched_byte_requant_control"]["final_step_kl_vs_full"] for s in m_streams]
    maint_ratio = [
        s[1]["policies"]["matched_byte_requant_control"]["total_maintenance_ms"]
        / max(s[1]["policies"]["streaming_single_seal_cast"]["total_maintenance_ms"], 1e-6)
        for s in m_streams
    ]

    b1 = ax.bar(x - w / 2, kl_aod, w, label="Single-Seal AOD (25% B)", color=C_TEAL, edgecolor=C_DARK, lw=0.55)
    b2 = ax.bar(x + w / 2, kl_mr, w, label="Matched Recomp. (25% B, $O(K^2)$)", color=C_ORANGE, edgecolor=C_DARK, lw=0.55, hatch="///")
    ax.set_yscale("log")
    for bi in range(len(m_streams)):
        top = max(kl_aod[bi], kl_mr[bi])
        if kl_mr[bi] > kl_aod[bi]:
            lbl = f"AOD {kl_mr[bi]/max(kl_aod[bi],1e-9):.1f}×↓\n({maint_ratio[bi]:.1f}× time)"
            col = "#0d5c45"
        else:
            lbl = f"Recomp {kl_aod[bi]/max(kl_mr[bi],1e-9):.1f}×↓\n({maint_ratio[bi]:.1f}× time)"
            col = "#7a4400"
        ax.text(x[bi], top * 1.35, lbl, ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in m_streams])
    ax.set_ylabel("Final-Step KL vs. Common Full-KV (Log)")
    ax.set_ylim(1e-6, 0.035)
    ax.set_title("(a) Matched-Byte Common-Ref Drift (25% B)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.0)

    # Panel (b): Delayed needle retrieval EM across all planted blocks
    ax = axes[1]
    em_full = [s[1]["policies"]["full_kv"]["delayed_retrieval_em_mean"] for s in m_streams]
    em_aod = [s[1]["policies"]["streaming_single_seal_cast"]["delayed_retrieval_em_mean"] for s in m_streams]
    em_mr = [s[1]["policies"]["matched_byte_requant_control"]["delayed_retrieval_em_mean"] for s in m_streams]
    em_req = [s[2]["policies"]["forbidden_requantize_control"]["delayed_retrieval_em_mean"] for s in m_streams]
    w4 = 0.19
    ax.bar(x - 1.5 * w4, em_full, w4, label="Full-KV", color=C_MID, edgecolor=C_DARK, lw=0.5)
    ax.bar(x - 0.5 * w4, em_aod, w4, label="Single-Seal AOD (25% B)", color=C_TEAL, edgecolor=C_DARK, lw=0.5)
    ax.bar(x + 0.5 * w4, em_mr, w4, label="Matched Recomp. (25% B)", color=C_BLUE, edgecolor=C_DARK, lw=0.5, hatch="///")
    ax.bar(x + 1.5 * w4, em_req, w4, label="2-Bit Stress (19% B)", color=C_ORANGE, edgecolor=C_DARK, lw=0.5, hatch="xxx")
    ax.text(1 + 1.5 * w4, 0.525, "0.50", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_RED)
    ax.text(3 - 0.5 * w4, 0.77, "0.75", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#7a4400",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in m_streams])
    ax.set_ylabel("Delayed Needle Retrieval EM (All Blocks)")
    ax.set_ylim(0, 1.18)
    ax.set_title("(b) Multi-Block Delayed Needle Retrieval")
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=5.9)

    # Panel (c): Running empirical block-level distortion diagnostic across 8x4096 boundaries
    ax = axes[2]
    b_idx = [r["boundary"] for r in q32["policies"]["streaming_single_seal_cast"]["boundary_trajectory"]]
    q_tau_aod = [r["cumulative_max_tau_cert"] for r in q32["policies"]["streaming_single_seal_cast"]["boundary_trajectory"]]
    q_tau_oe = [r["cumulative_max_tau_cert"] for r in q32["policies"]["streaming_single_seal_out_err"]["boundary_trajectory"]]
    l_tau_aod = [r["cumulative_max_tau_cert"] for r in l32["policies"]["streaming_single_seal_cast"]["boundary_trajectory"]]
    l_tau_oe = [r["cumulative_max_tau_cert"] for r in l32["policies"]["streaming_single_seal_out_err"]["boundary_trajectory"]]

    ax.plot(b_idx, q_tau_aod, "o-", color=C_TEAL, lw=1.8, ms=4.8, label="Qwen7B Single-Seal AOD")
    ax.plot(b_idx, q_tau_oe, "^--", color=C_ORANGE, lw=1.5, ms=4.3, label="Qwen7B Single-Seal Curr.-Out")
    ax.plot(b_idx, l_tau_aod, "s-", color=C_BLUE, lw=1.8, ms=4.8, label="Llama8B Single-Seal AOD")
    ax.plot(b_idx, l_tau_oe, "D:", color=C_PURPLE, lw=1.5, ms=4.0, label="Llama8B Single-Seal Curr.-Out")
    ax.set_xticks(b_idx)
    ax.set_xlabel("Sealing Boundary $k$ (4,096 Tokens / Block)")
    ax.set_ylabel(r"Running Empirical Diagnostic $\max_{b \leq k}\hat{\tau}_b^{\mathrm{emp}}$")
    ax.set_ylim(0.55, 2.04)
    ax.set_title("(c) Running Empirical Block Distortion Diagnostic")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.1)

    fig.tight_layout()
    _save(fig, "fig3_streaming_stability")


# =============================================================================
# Figure 4: Systems Memory (MiB), Batch-1 TPOT, and Capacity vs Rate (P7)
# (Linear projected aggregate throughput moved to Appendix Fig. A3!)
# =============================================================================

def make_fig4_memory_runtime() -> None:
    sys_d = _load(VERIF / "pub4_complete_audit.json")["p7_systems_mib_gib"]
    cfgs = [
        ("Qwen\n4K", "qwen7b_4096"),
        ("Qwen\n8K", "qwen7b_8192"),
        ("Qwen\n32K", "qwen7b_32768"),
        ("Llama\n4K", "llama8b_4096"),
        ("Llama\n8K", "llama8b_8192"),
        ("Llama\n32K", "llama8b_32768"),
    ]
    x = np.arange(len(cfgs))
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6))

    # Panel (a): Persistent pre-decode KV & 1-layer transient buffer (MiB, Online AOD = Offline-Guided)
    ax = axes[0]
    w = 0.35
    full_mib = [sys_d[k]["policies"]["full_kv"]["pre_decode_mib"] for _, k in cfgs]
    aod_mib = [sys_d[k]["policies"]["alloc_cast_online_vectorized"]["pre_decode_mib"] for _, k in cfgs]
    trans_mib = [sys_d[k]["policies"]["alloc_cast_online_vectorized"]["transient_1layer_mib"] for _, k in cfgs]

    ax.bar(x - w / 2, full_mib, w, label="Full-KV Persistent (MiB)", color=C_MID, edgecolor=C_DARK, lw=0.5)
    ax.bar(x + w / 2, aod_mib, w, label="Packed AOD Persistent (MiB)", color=C_TEAL, edgecolor=C_DARK, lw=0.5)
    ax.bar(x + w / 2, trans_mib, w, bottom=aod_mib, label="+1-Layer Transient (MiB)", color=C_SKY, edgecolor=C_DARK, lw=0.5, hatch="///")
    ax.set_yscale("log")
    for i in range(len(cfgs)):
        red = full_mib[i] / aod_mib[i]
        ax.text(x[i] + w / 2, (aod_mib[i] + trans_mib[i]) * 1.18, f"{red:.1f}×", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#0d5c45")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cfgs])
    ax.set_ylabel("GPU KV Memory (MiB, Log Scale)")
    ax.set_ylim(25, 11500)
    ax.set_title("(a) Persistent Packed KV & Transient VRAM")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.2)

    # Panel (b): Measured Batch-1 TPOT decomposition (Online AOD vs Uniform K4V2 vs Full-KV)
    ax = axes[1]
    w3 = 0.26
    t_full = [sys_d[k]["policies"]["full_kv"]["tpot_ms"] for _, k in cfgs]
    t_k4v2 = [sys_d[k]["policies"]["uniform_k4v2"]["tpot_ms"] for _, k in cfgs]
    d_k4v2 = [sys_d[k]["policies"]["uniform_k4v2"]["dequant_ms"] for _, k in cfgs]
    t_aod = [sys_d[k]["policies"]["alloc_cast_online_vectorized"]["tpot_ms"] for _, k in cfgs]
    d_aod = [sys_d[k]["policies"]["alloc_cast_online_vectorized"]["dequant_ms"] for _, k in cfgs]

    ax.bar(x - w3, t_full, w3, label="Full-KV TPOT", color=C_MID, edgecolor=C_DARK, lw=0.5)
    ax.bar(x, [t - d for t, d in zip(t_k4v2, d_k4v2)], w3, label="K4V2 Compute+Attn", color="#fdd0a2", edgecolor=C_DARK, lw=0.5)
    ax.bar(x, d_k4v2, w3, bottom=[t - d for t, d in zip(t_k4v2, d_k4v2)], label="K4V2 PyTorch Unpack", color=C_ORANGE, edgecolor=C_DARK, lw=0.5, hatch="///")
    ax.bar(x + w3, [t - d for t, d in zip(t_aod, d_aod)], w3, label="Online AOD Compute+Attn", color=C_SKY, edgecolor=C_DARK, lw=0.5)
    ax.bar(x + w3, d_aod, w3, bottom=[t - d for t, d in zip(t_aod, d_aod)], label="Online AOD PyTorch Unpack", color=C_BLUE, edgecolor=C_DARK, lw=0.5, hatch="xxx")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cfgs])
    ax.set_ylabel("Measured Batch-1 TPOT (ms / token)")
    ax.set_ylim(0, 240)
    ax.set_title("(b) Batch-1 Decode Latency Decomposition")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.0)

    # Panel (c): Estimated Max Batch Capacity vs Measured Batch-1 Rate (NO projected throughput here!)
    ax = axes[2]
    w2 = 0.34
    cap_mult = [sys_d[k]["policies"]["alloc_cast_online_vectorized"]["est_batch_mult"] for _, k in cfgs]
    b1_ratio = [sys_d[k]["policies"]["alloc_cast_online_vectorized"]["b1_ratio_vs_full"] for _, k in cfgs]
    ax.bar(x - w2 / 2, cap_mult, w2, label="Estimated Max Batch Capacity (×)", color=C_TEAL, edgecolor=C_DARK, lw=0.5)
    ax.bar(x + w2 / 2, b1_ratio, w2, label="Measured Batch-1 tok/s Ratio (×)", color=C_RED, edgecolor=C_DARK, lw=0.5, hatch="///")
    ax.axhline(1.0, color=C_DARK, ls="--", lw=0.85)
    for i in range(len(cfgs)):
        ax.text(x[i] - w2 / 2, cap_mult[i] + 0.09, f"{cap_mult[i]:.2f}×", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#0d5c45")
        ax.text(x[i] + w2 / 2, b1_ratio[i] + 0.09, f"{b1_ratio[i]:.2f}×", ha="center", va="bottom", fontsize=6.3, color=C_RED)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cfgs])
    ax.set_ylabel("Ratio vs. Full-KV (1.0× = Parity)")
    ax.set_ylim(0, 4.95)
    ax.set_title("(c) Estimated Capacity vs. Measured B1 Rate")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.3)

    fig.tight_layout()
    _save(fig, "fig4_memory_runtime")


# =============================================================================
# Appendix Figure A1: Precision-Isolated CUDA Layer-0 Sensitivity Sweep
# =============================================================================

def make_app_fig1_sensitivity() -> None:
    cq = _load(P2 / "confound_audit_qwen7b_4k.json")["sensitivity_audit"]["by_dtype"]
    cl = _load(P2 / "confound_audit_llama8b_4k.json")["sensitivity_audit"]["by_dtype"]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.35))
    styles = [("bfloat16", "o-", C_ORANGE, "bfloat16 (7-bit mantissa)"),
              ("float16", "s--", C_BLUE, "float16 (10-bit mantissa)"),
              ("float32", "^:", C_TEAL, "float32 (23-bit mantissa)")]

    for ax, dat, title in [(axes[0], cq, "(a) Qwen2.5-7B Layer-0 Perturbation (CUDA)"),
                           (axes[1], cl, "(b) Llama-3.1-8B Layer-0 Perturbation (CUDA)")]:
        for dt, fmt, col, lab in styles:
            pts = {}
            for sw_key in ("sub_ulp_sweep", "compression_scale_sweep"):
                if sw_key in dat[dt]:
                    for r in dat[dt][sw_key]["per_layer"]["layer_0"]["eps_sweep"]:
                        pts[float(r["eps"])] = float(r["logit_linf_mean"])
            xs = sorted(pts.keys())
            ax.loglog(xs, [pts[e] for e in xs], fmt, color=col, lw=1.7, ms=4.8, label=lab)
        ax.axvline(0.1, color="#555555", ls="--", lw=0.8)
        ax.text(0.085, ax.get_ylim()[0] * 2.5, "Comp. scale →", ha="right", fontsize=6.8, color="#444444")
        ax.set_xlabel(r"Attention Output Perturbation $\epsilon = \|\Delta O_0\|_2$")
        ax.set_ylabel(r"Mean Logit Perturbation $\|\Delta z\|_\infty$")
        ax.set_title(title)
        ax.legend(loc="lower right", frameon=True, framealpha=0.95)

    fig.tight_layout()
    _save(fig, "app_fig1_sensitivity")


# =============================================================================
# Appendix Figure A2: 10-Way Protection, 32K Baselines (P6 labels), Knapsack/GiB
# =============================================================================

def make_app_fig2_baselines_protection() -> None:
    p0 = _load(P3 / "p0_pass2_audit.json")
    q32 = _load(P3 / "p1_p3_p4_qwen7b_32768.json")
    l32 = _load(P3 / "p1_p3_p4_llama8b_32768.json")

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.55))

    # Panel (a): 10-way residual protection on Qwen7B 32K (4-bit base)
    ax = axes[0]
    bkeys = ["0.25pct", "0.50pct", "1.00pct", "2.00pct"]
    xs = np.arange(len(bkeys))
    p1 = q32["p1_ten_way_protection_ablation"]["4bit"]
    curves = [
        ("no_protection", "No Protection", ":", C_DARK),
        ("combined_residual_norm_protection", "Combined Resid. Norm", "v--", "#c51b7d"),
        ("recent_token_protection", "Recent Tokens", "x--", "#8c510a"),
        ("attention_frequency_protection", "Attention Frequency", "s--", C_PURPLE),
        ("current_output_error_protection", "Current Output Error", "^--", C_ORANGE),
        ("cast_contribution_weighted_protection", "AOD Contrib.-Weighted", "o-", C_TEAL),
        ("retrospective_oracle_protection", "Retrospective Oracle", "D:", C_BLUE),
    ]
    for sk, lab, fmt, col in curves:
        ys = [p1[bk][sk]["dH_mean"] for bk in bkeys]
        ax.plot(xs, ys, fmt, color=col, lw=1.9 if "cast" in sk else 1.25, ms=4.6, label=lab)
    ax.set_xticks(xs)
    ax.set_xticklabels(["+0.25%", "+0.50%", "+1.00%", "+2.00%"])
    ax.set_xlabel("Extra BF16 Protection Budget (% Full KV)")
    ax.set_ylabel(r"Held-Out AOD $d_H$ (Lower Better)")
    ax.set_title("(a) 10-Way Protection: Qwen7B 32K (4-bit)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.16), frameon=True, framealpha=0.95, fontsize=6.0)

    # Panel (b): 32K Offline Baselines with exact P6 labels
    ax = axes[1]
    b_items = [
        ("KVQuant\napprox.", q32["p4_contemporary_baselines"]["kvquant_3bit_post_rope_approx"]["test_dH_256_mean"],
         l32["p4_contemporary_baselines"]["kvquant_3bit_post_rope_approx"]["test_dH_256_mean"]),
        ("MiKV-\nstyle", q32["p4_contemporary_baselines"]["mikv_25pct_faithful"]["test_dH_256_mean"],
         l32["p4_contemporary_baselines"]["mikv_25pct_faithful"]["test_dH_256_mean"]),
        ("AATC-\nstyle", q32["p4_contemporary_baselines"]["aatc_whitened_3bit"]["test_dH_256_mean"],
         l32["p4_contemporary_baselines"]["aatc_whitened_3bit"]["test_dH_256_mean"]),
        ("ReadKV\nsim.", q32["p4_contemporary_baselines"]["readkv_progressive_sim"]["test_dH_256_mean"],
         l32["p4_contemporary_baselines"]["readkv_progressive_sim"]["test_dH_256_mean"]),
        ("KVTuner-\nstyle", q32["p3_objective_isolated_allocation"]["25pct"]["kvtuner_layerwise"]["test_dH_256_mean"],
         l32["p3_objective_isolated_allocation"]["25pct"]["kvtuner_layerwise"]["test_dH_256_mean"]),
        ("RateQuant-\nstyle", q32["p3_objective_isolated_allocation"]["25pct"]["ratequant_waterfilling"]["test_dH_256_mean"],
         l32["p3_objective_isolated_allocation"]["25pct"]["ratequant_waterfilling"]["test_dH_256_mean"]),
        ("Curr.-Out\n(DP)", q32["p3_objective_isolated_allocation"]["25pct"]["current_output_error"]["test_dH_256_mean"],
         l32["p3_objective_isolated_allocation"]["25pct"]["current_output_error"]["test_dH_256_mean"]),
        ("AOD\n(DP)", q32["p3_objective_isolated_allocation"]["25pct"]["finite_horizon_dH"]["test_dH_256_mean"],
         l32["p3_objective_isolated_allocation"]["25pct"]["finite_horizon_dH"]["test_dH_256_mean"]),
    ]
    xb = np.arange(len(b_items))
    wb = 0.36
    ax.bar(xb - wb / 2, [r[1] for r in b_items], wb, label="Qwen2.5-7B 32K", color=C_ORANGE, edgecolor=C_DARK, lw=0.45, hatch="///")
    ax.bar(xb + wb / 2, [r[2] for r in b_items], wb, label="Llama-3.1-8B 32K", color=C_BLUE, edgecolor=C_DARK, lw=0.45)
    ax.set_yscale("log")
    ax.set_xticks(xb)
    ax.set_xticklabels([r[0] for r in b_items], fontsize=6.1)
    ax.set_ylabel(r"Held-Out AOD $d_H$ (Log Scale, Lower Better)")
    ax.set_ylim(0.015, 14.0)
    ax.set_title("(b) 32K Offline Baselines (Local Impls.)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.5)

    # Panel (c): Knapsack Exactness (left axis) & Packed GiB VRAM (right axis — dual y-axis)
    ax = axes[2]
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)
    ce1 = p0["p0_5_mckp_optimality_audit"]["counterexample_1_lp_dominated_interior"]
    ce2 = p0["p0_5_mckp_optimality_audit"]["counterexample_2_hull_boundary_packing"]
    p2_vram = p0["p0_1_raw_metric_and_sig_audit"]["reproduced_runs"]["inference_llama8b_32768_k020.json"]["working_vs_packed_bytes_prompt0"]["cast_observability_alloc"]
    labels_c = ["MCKP CE1\n(Interior)", "MCKP CE2\n(Packing)", "Llama 32K\nVRAM (GiB)"]
    xc = np.arange(len(labels_c))
    wc = 0.34
    # Left axis: dimensionless MCKP risk
    risk_old = [ce1["hull_greedy_risk"], ce2["hull_greedy_risk"]]
    risk_new = [ce1["exact_dp_risk"], ce2["exact_dp_risk"]]
    b_o = ax.bar(xc[:2] - wc / 2, risk_old, wc, label="Hull Greedy / Unpacked", color=C_ORANGE, edgecolor=C_DARK, lw=0.5, hatch="///")
    b_n = ax.bar(xc[:2] + wc / 2, risk_new, wc, label="Exact DP / Physically Packed", color=C_TEAL, edgecolor=C_DARK, lw=0.5)
    ax.text(b_o[0].get_x() + b_o[0].get_width() / 2, risk_old[0] + 0.45, f"+{ce1['greedy_suboptimality_gap_pct']:.1f}%",
            ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_RED)
    ax.text(b_o[1].get_x() + b_o[1].get_width() / 2, risk_old[1] + 0.45, f"+{ce2['greedy_suboptimality_gap_pct']:.1f}%",
            ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_RED)
    # Right axis: Llama 32K VRAM (GiB)
    v_old = p2_vram["pytorch_working_kv_bytes"] / (1024 ** 3)
    v_new = p2_vram["packed_logical_bytes"] / (1024 ** 3)
    b_vo = ax_r.bar([xc[2] - wc / 2], [v_old], wc, color=C_ORANGE, edgecolor=C_DARK, lw=0.5, hatch="///")
    ax_r.bar([xc[2] + wc / 2], [v_new], wc, color=C_TEAL, edgecolor=C_DARK, lw=0.5)
    ax_r.text(b_vo[0].get_x() + b_vo[0].get_width() / 2, v_old + 0.12, f"{p2_vram['working_to_packed_ratio']:.2f}×",
              ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_RED)
    ax.axvline(1.5, color="#888888", ls=":", lw=0.85)
    ax.set_xticks(xc)
    ax.set_xticklabels(labels_c)
    ax.set_ylabel("MCKP Objective Risk (Left)")
    ax.set_ylim(0, 26.5)
    ax_r.set_ylabel("Allocated VRAM, GiB (Right)", color="#1f4e79")
    ax_r.tick_params(axis="y", colors="#1f4e79")
    ax_r.set_ylim(0, 4.6)
    ax.set_title("(c) Knapsack Exactness & Packed Storage")
    ax.legend(handles=[b_o, b_n], loc="upper right", frameon=True, framealpha=0.95, fontsize=6.0)

    fig.tight_layout()
    _save(fig, "app_fig2_baselines_protection")


# =============================================================================
# Appendix Figure A3: 4K Component Attribution & Linear Projected Throughput
# =============================================================================

def make_app_fig3_attribution_and_proj() -> None:
    audit = _load(P3 / "pub1_comprehensive_audit.json")
    sys_d = _load(VERIF / "pub4_complete_audit.json")["p7_systems_mib_gib"]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.5))

    # Panel (a): 4K Component Attribution (relative % is invariant between 47- and 48-token scales!)
    ax = axes[0]
    fq = audit["factorial_4k_audit"]["qwen7b_4k"]
    fl = audit["factorial_4k_audit"]["llama8b_4k"]
    f_specs = [
        ("Resid.\nProt.", "residual_prot_4bit"),
        ("Prot.\nScorer", "prot_scorer_swap_cast_vs_outerr"),
        ("Depth\nWeights", "depth_weights_thm3_vs_flat"),
        ("Safe\nCalib.", "safe_calibration_thm2b_vs_none"),
        ("Online\nAOD", "online_cast_dH_vs_outerr"),
        ("Offline-\nGuided*", "off_plus_on_cast_vs_outerr"),
    ]
    xf = np.arange(len(f_specs))
    wf = 0.35
    q_rels, l_rels = [], []
    q_lo, q_hi, l_lo, l_hi = [], [], [], []
    for _, fk in f_specs:
        vq, vl = fq[fk], fl[fk]
        q_rels.append(vq["rel_mean_pct"])
        l_rels.append(vl["rel_mean_pct"])
        ql = 100.0 * vq["boot_ci95_obs"][0] / max(vq["mean_b"], 1e-12)
        qh = 100.0 * vq["boot_ci95_obs"][1] / max(vq["mean_b"], 1e-12)
        ll = 100.0 * vl["boot_ci95_obs"][0] / max(vl["mean_b"], 1e-12)
        lh = 100.0 * vl["boot_ci95_obs"][1] / max(vl["mean_b"], 1e-12)
        q_lo.append(max(0.0, vq["rel_mean_pct"] - ql))
        q_hi.append(max(0.0, qh - vq["rel_mean_pct"]))
        l_lo.append(max(0.0, vl["rel_mean_pct"] - ll))
        l_hi.append(max(0.0, lh - vl["rel_mean_pct"]))

    bq = ax.bar(xf - wf / 2, q_rels, wf, yerr=[q_lo, q_hi], capsize=2.2, error_kw={"lw": 0.85, "color": C_DARK},
                label="Qwen2.5-7B 4K", color=C_ORANGE, edgecolor=C_DARK, lw=0.5, hatch="///")
    bl = ax.bar(xf + wf / 2, l_rels, wf, yerr=[l_lo, l_hi], capsize=2.2, error_kw={"lw": 0.85, "color": C_DARK},
                label="Llama-3.1-8B 4K", color=C_BLUE, edgecolor=C_DARK, lw=0.5)
    bq[-1].set_hatch("xxx")
    bl[-1].set_hatch("xxx")
    ax.axhline(0.0, color=C_DARK, lw=0.8)
    ax.set_xticks(xf)
    ax.set_xticklabels([s[0] for s in f_specs], fontsize=7.2)
    ax.set_ylabel("Relative 47-Token KL Change (%, 95% CI)")
    ax.set_ylim(-86, 18)
    ax.set_title("(a) 4K Component Attribution (n=100 / model)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 0.02), ncol=2, frameon=True, framealpha=0.95, fontsize=6.6)
    ax.text(0.02, 0.92, "*Combines AOD, offline reg., & +0.2 pp avg (+0.8–1.1 pp short LB)",
            transform=ax.transAxes, fontsize=5.9, style="italic", color="#444444")

    # Panel (b): Linear Projected Aggregate Throughput (explicitly separated from measured systems!)
    ax = axes[1]
    cfgs = [
        ("Qwen\n4K", "qwen7b_4096"), ("Qwen\n8K", "qwen7b_8192"), ("Qwen\n32K", "qwen7b_32768"),
        ("Llama\n4K", "llama8b_4096"), ("Llama\n8K", "llama8b_8192"), ("Llama\n32K", "llama8b_32768"),
    ]
    xp = np.arange(len(cfgs))
    wp = 0.27
    proj_k4v2 = [sys_d[k]["policies"]["uniform_k4v2"]["proj_agg_tok_s"] / sys_d[k]["policies"]["full_kv"]["proj_agg_tok_s"] for _, k in cfgs]
    proj_on = [sys_d[k]["policies"]["alloc_cast_online_vectorized"]["proj_agg_tok_s"] / sys_d[k]["policies"]["full_kv"]["proj_agg_tok_s"] for _, k in cfgs]
    proj_off = [sys_d[k]["policies"]["alloc_cast_offline_plus_online_prot"]["proj_agg_tok_s"] / sys_d[k]["policies"]["full_kv"]["proj_agg_tok_s"] for _, k in cfgs]

    ax.bar(xp - wp, proj_k4v2, wp, label="Uniform K4V2 (proj.)", color=C_ORANGE, edgecolor=C_DARK, lw=0.5, hatch="///")
    ax.bar(xp, proj_on, wp, label="Online AOD (proj.)", color=C_TEAL, edgecolor=C_DARK, lw=0.5)
    ax.bar(xp + wp, proj_off, wp, label="Offline-Guided (proj.)", color=C_BLUE, edgecolor=C_DARK, lw=0.5, hatch="xxx")
    ax.axhline(1.0, color=C_DARK, ls="--", lw=0.85)
    for i in range(len(cfgs)):
        ax.text(xp[i], max(proj_on[i], proj_off[i]) + 0.05, f"{proj_on[i]:.2f}×", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels([c[0] for c in cfgs])
    ax.set_ylabel("Linear Projected Agg. tok/s Ratio (Not Measured)")
    ax.set_ylim(0, 1.98)
    ax.set_title("(b) Linear Projected Aggregate Throughput (Unmeasured)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.6)
    ax.text(0.02, 0.92, "Concurrent per-request batch cap × Measured Batch-1 tok/s",
            transform=ax.transAxes, fontsize=5.8, style="italic", color="#444444")

    fig.tight_layout()
    _save(fig, "app_fig3_attribution_and_proj")


def main() -> None:
    global FIGS
    parser = argparse.ArgumentParser(description="Generate all Pass 4 publication figures.")
    parser.add_argument("--out-dir", type=Path, default=FIGS, help="Output directory for generated PDF/PNG figures.")
    args = parser.parse_args()
    FIGS = args.out_dir
    make_fig1_hidden_mass()
    make_fig_protocol_timeline()
    make_fig2_aod_efficacy()
    make_fig3_streaming()
    make_fig4_memory_runtime()
    make_app_fig1_sensitivity()
    make_app_fig2_baselines_protection()
    make_app_fig3_attribution_and_proj()


if __name__ == "__main__":
    main()
