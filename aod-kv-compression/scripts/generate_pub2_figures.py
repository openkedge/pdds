#!/usr/bin/env python3
"""Publication Pass 2: Generate all 4 principal figures + 2 appendix figures
directly from archived machine-readable JSON artifacts using neutral,
descriptive scientific terminology (zero internal research-management terms).

Principal Figures:
  1. figures/fig1_hidden_mass.{pdf,png}
     Hidden historical partition mass and continuation error (3 panels).
  2. figures/fig2_aod_efficacy.{pdf,png}
     Controlled efficacy of AOD-guided allocation and 4K component attribution (3 panels).
  3. figures/fig3_streaming_stability.{pdf,png}
     Single-seal streaming stability vs. combined recompression stress test (3 panels).
  4. figures/fig4_memory_runtime.{pdf,png}
     Physical memory capacity and batch-one runtime trade-offs (3 panels).

Appendix Figures:
  A1. figures/app_fig1_sensitivity.{pdf,png}
      Precision-isolated CUDA Layer-0 sensitivity sweep (2 panels).
  A2. figures/app_fig2_baselines_protection.{pdf,png}
      10-way residual protection at 32K, 32K baselines, and knapsack/storage audit (3 panels).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
P3 = ROOT / "output/pass3"
P2 = ROOT / "output/pass2"
ATLAS = ROOT / "output/atlas"
FIGS = ROOT / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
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

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.55))

    # Panel (a): Zero-output-error pure partition-mass shifts
    ax = axes[0]
    models = ["Qwen2.5-0.5B\n(1K)", "Qwen2.5-7B\n(4K)", "Llama-3.1-8B\n(4K)"]
    datasets = [cp_05, cp_q7, cp_l8]
    e_vals, suf_vals, suf_p95 = [], [], []
    for ds in datasets:
        pm = [r for r in ds["records"] if r["method"].startswith("pure_mass_shift")]
        e_vals.append(float(np.mean([r["hist_only_out_err_mean"] for r in pm])))
        suf_vals.append(float(np.mean([r["actual_suffix_err_mean"] for r in pm])))
        suf_p95.append(float(np.mean([r["actual_suffix_err_p95"] for r in pm])))

    x = np.arange(len(models))
    w = 0.27
    b1 = ax.bar(x - w, e_vals, w, label=r"Static error $e$ ($H=0$)", color="#999999", edgecolor="#333333", linewidth=0.6)
    b2 = ax.bar(x, suf_vals, w, label="Continuation error (mean)", color="#1b9e77", edgecolor="#114d3b", linewidth=0.6)
    b3 = ax.bar(x + w, suf_p95, w, label="Continuation error (p95)", color="#0b57d0", alpha=0.85, edgecolor="#073785", linewidth=0.6)
    for bar, val in zip(b2, suf_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.03, f"{val:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    for bar, val in zip(b3, suf_p95):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.03, f"{val:.2f}", ha="center", va="bottom", fontsize=6.8)
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, 0.025, "0.00", ha="center", va="bottom", fontsize=6.8, color="#444444")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Mean Attention Output Error (L2)")
    ax.set_ylim(0, max(suf_p95) * 1.24)
    ax.set_title("(a) Zero-Static-Error Pure Mass Shifts")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.7)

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
    ax.bar(x - w, rhos_q7all, w, label="Qwen7B 4K (all layers)", color="#d95f02", alpha=0.85, edgecolor="#7a3400", linewidth=0.5)
    ax.bar(x, rhos_q7calm, w, label="Qwen7B 4K (non-outlier)", color="#e6ab02", edgecolor="#7d5c00", linewidth=0.5)
    ax.bar(x + w, rhos_l8, w, label="Llama8B 4K (all layers)", color="#0b57d0", edgecolor="#063175", linewidth=0.5)
    for i, (v1, v2, v3) in enumerate(zip(rhos_q7all, rhos_q7calm, rhos_l8)):
        if i == 3:
            ax.text(i - w, v1 + 0.015, f"{v1:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
            ax.text(i, v2 + 0.015, f"{v2:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
            ax.text(i + w, v3 + 0.015, f"{v3:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(pred_labels)
    ax.set_ylabel(r"Spearman $\rho$ with Continuation Error")
    ax.set_ylim(0, 1.06)
    ax.set_title("(b) Predicting Realized Continuation Error")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.7)

    # Panel (c): Horizon sweep phase transition H=0 -> H>=32 at 32K (25% B)
    ax = axes[2]
    hs = ["0", "32", "128", "256", "512", "2048", "inf"]
    h_labs = ["0\n(Static)", "32", "128", "256", "512", "2K", r"$\infty$"]
    q_lse = [p3_q32["p3_horizon_sweep_25pct"][h]["test_lse_err_mean"] for h in hs]
    l_lse = [p3_l32["p3_horizon_sweep_25pct"][h]["test_lse_err_mean"] for h in hs]
    q_lse_rel = [100.0 * v / q_lse[0] for v in q_lse]
    l_lse_rel = [100.0 * v / l_lse[0] for v in l_lse]
    q_dh = [p3_q32["p3_horizon_sweep_25pct"][h]["test_dH_256_mean"] for h in hs]
    l_dh = [p3_l32["p3_horizon_sweep_25pct"][h]["test_dH_256_mean"] for h in hs]
    q_dh_rel = [100.0 * v / q_dh[0] for v in q_dh]
    l_dh_rel = [100.0 * v / l_dh[0] for v in l_dh]

    xh = np.arange(len(hs))
    ax.plot(xh, q_lse_rel, "o-", color="#d95f02", lw=1.8, ms=4.5, label="Qwen7B 32K log-mass err")
    ax.plot(xh, l_lse_rel, "s-", color="#0b57d0", lw=1.8, ms=4.5, label="Llama8B 32K log-mass err")
    ax.plot(xh, q_dh_rel, "o--", color="#d95f02", alpha=0.65, lw=1.3, ms=3.8, label=r"Qwen7B 32K AOD $d_H$")
    ax.plot(xh, l_dh_rel, "s--", color="#0b57d0", alpha=0.65, lw=1.3, ms=3.8, label=r"Llama8B 32K AOD $d_H$")
    ax.axhline(100.0, color="#555555", ls=":", lw=0.8)
    ax.set_xticks(xh)
    ax.set_xticklabels(h_labs)
    ax.set_xlabel("Allocation Horizon $H$ (Exact DP, 25% Bytes)")
    ax.set_ylabel("Held-Out Error (% of $H=0$ Baseline)")
    ax.set_ylim(74, 105)
    ax.set_title("(c) Horizon Transition at 32K (25% Bytes)")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.50), frameon=True, framealpha=0.94, fontsize=6.5)

    fig.tight_layout()
    _save(fig, "fig1_hidden_mass")


# =============================================================================
# Figure 2: Controlled Efficacy of AOD-Guided Allocation (3 Panels)
# =============================================================================

def make_fig2_aod_efficacy() -> None:
    audit = _load(P3 / "pub1_comprehensive_audit.json")
    dq4 = _load(P3 / "p5_quality_qwen7b_4096_b25.json")["policy_summary"]
    dq8 = _load(P3 / "p5_quality_qwen7b_8192_b25.json")["policy_summary"]
    dq32 = _load(P3 / "p5_quality_qwen7b_32768_b25.json")["policy_summary"]
    dl4 = _load(P3 / "p5_quality_llama8b_4096_b25.json")["policy_summary"]
    dl8 = _load(P3 / "p5_quality_llama8b_8192_b25.json")["policy_summary"]
    dl32 = _load(P3 / "p5_quality_llama8b_32768_b25.json")["policy_summary"]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.75))

    pols = [
        ("kvtuner_layerwise", "KVTuner-style", "#bdbdbd", None),
        ("ratequant_waterfilling", "RateQuant-style", "#9e9ac8", None),
        ("uniform_k4v2", "Uniform K4V2", "#fd8d3c", None),
        ("alloc_current_output_error", "Current-Out (Online)", "#4292c6", None),
        ("alloc_cast_dH_256", "AOD (Online)", "#1b9e77", None),
        ("alloc_cast_offline_plus_online_prot", "Offline-Guided*", "#08519c", "//"),
    ]

    for ax, runs_m, title, ymax in [
        (axes[0], [("4K\n(n=100)", dq4), ("8K\n(n=100)", dq8), ("32K\n(n=30)", dq32)],
         "(a) Qwen2.5-7B Live KL (25% Bytes)", 0.275),
        (axes[1], [("4K\n(n=100)", dl4), ("8K\n(n=100)", dl8), ("32K\n(n=30)", dl32)],
         "(b) Llama-3.1-8B Live KL (25% Bytes)", 0.098),
    ]:
        x = np.arange(len(runs_m))
        w = 0.13
        for pi, (pk, lab, col, hatch) in enumerate(pols):
            ys = [rm[1][pk]["next_token_kl_mean"] for rm in runs_m]
            offs = (pi - 2.5) * w
            bars = ax.bar(x + offs, ys, w, color=col, hatch=hatch, edgecolor="#222222", linewidth=0.45, label=lab)
            if pk in ("alloc_cast_dH_256", "alloc_cast_offline_plus_online_prot"):
                for bi, bar in enumerate(bars):
                    oe = runs_m[bi][1]["alloc_current_output_error"]["next_token_kl_mean"]
                    rel = 100.0 * (ys[bi] - oe) / oe
                    color_txt = "#b3261e" if rel > 0 else "#0f5132"
                    y_txt = ys[bi] + (0.0045 if ymax > 0.15 else 0.0020)
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        y_txt,
                        f"{rel:+.0f}%",
                        ha="center", va="bottom", fontsize=6.1, fontweight="bold",
                        color=color_txt, rotation=90,
                    )
        ax.set_xticks(x)
        ax.set_xticklabels([rm[0] for rm in runs_m])
        ax.set_ylabel("Mean Next-Token KL vs. Full-KV (Lower Better)")
        ax.set_ylim(0, ymax)
        ax.set_title(title)
        ax.legend(loc="upper left" if ymax > 0.15 else "upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=5.8)

    # Panel (c): 4K Component Attribution with 95% paired bootstrap CIs
    ax = axes[2]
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
    q_err_lo, q_err_hi, l_err_lo, l_err_hi = [], [], [], []
    for _, fk in f_specs:
        vq, vl = fq[fk], fl[fk]
        q_rels.append(vq["rel_mean_pct"])
        l_rels.append(vl["rel_mean_pct"])
        q_lo_pct = 100.0 * vq["boot_ci95_obs"][0] / max(vq["mean_b"], 1e-12)
        q_hi_pct = 100.0 * vq["boot_ci95_obs"][1] / max(vq["mean_b"], 1e-12)
        l_lo_pct = 100.0 * vl["boot_ci95_obs"][0] / max(vl["mean_b"], 1e-12)
        l_hi_pct = 100.0 * vl["boot_ci95_obs"][1] / max(vl["mean_b"], 1e-12)
        q_err_lo.append(max(0.0, vq["rel_mean_pct"] - q_lo_pct))
        q_err_hi.append(max(0.0, q_hi_pct - vq["rel_mean_pct"]))
        l_err_lo.append(max(0.0, vl["rel_mean_pct"] - l_lo_pct))
        l_err_hi.append(max(0.0, l_hi_pct - vl["rel_mean_pct"]))

    bars_q = ax.bar(xf - wf / 2, q_rels, wf, yerr=[q_err_lo, q_err_hi], capsize=2.2,
                    error_kw={"lw": 0.8, "color": "#552200"}, label="Qwen2.5-7B 4K",
                    color="#d95f02", edgecolor="#552200", linewidth=0.5)
    bars_l = ax.bar(xf + wf / 2, l_rels, wf, yerr=[l_err_lo, l_err_hi], capsize=2.2,
                    error_kw={"lw": 0.8, "color": "#052a63"}, label="Llama-3.1-8B 4K",
                    color="#0b57d0", edgecolor="#052a63", linewidth=0.5)
    bars_q[-1].set_hatch("//")
    bars_l[-1].set_hatch("//")
    ax.axhline(0.0, color="#222222", lw=0.8)
    ax.set_xticks(xf)
    ax.set_xticklabels([s[0] for s in f_specs], fontsize=6.9)
    ax.set_ylabel("Relative Live KL Change (%, 95% CI)")
    ax.set_ylim(-76, 17)
    ax.set_title("(c) 4K Component Attribution (n=100/model)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.6)
    ax.text(0.02, 0.92, "*Combines AOD, offline reg., & +0.2 pp avg (+0.8–1.1 pp short LB)",
            transform=ax.transAxes, fontsize=5.3, style="italic", color="#444444")

    fig.tight_layout()
    _save(fig, "fig2_aod_efficacy")


# =============================================================================
# Figure 3: Single-Seal Streaming Stability (3 Panels: a=KL, b=EM, c=Cert)
# =============================================================================

def make_fig3_streaming() -> None:
    q8 = _load(P3 / "p6_streaming_qwen7b_4x2048.json")
    q32 = _load(P3 / "p6_streaming_qwen7b_8x4096.json")
    l8 = _load(P3 / "p6_streaming_llama8b_4x2048.json")
    l32 = _load(P3 / "p6_streaming_llama8b_8x4096.json")

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.55))

    streams = [
        ("Qwen7B\n4×2K", q8),
        ("Qwen7B\n8×4K", q32),
        ("Llama8B\n4×2K", l8),
        ("Llama8B\n8×4K", l32),
    ]
    x = np.arange(len(streams))
    w = 0.25

    # Panel (a): Final-step KL vs Full-KV (log scale)
    ax = axes[0]
    kl_aod = [s[1]["policies"]["streaming_single_seal_cast"]["final_step_kl_vs_full"] for s in streams]
    kl_oe = [s[1]["policies"]["streaming_single_seal_out_err"]["final_step_kl_vs_full"] for s in streams]
    kl_req = [s[1]["policies"]["forbidden_requantize_control"]["final_step_kl_vs_full"] for s in streams]

    ax.bar(x - w, kl_aod, w, label="Single-Seal AOD (25% B)", color="#1b9e77", edgecolor="#0d4f3b", lw=0.5)
    ax.bar(x, kl_oe, w, label="Single-Seal Current-Out (25% B)", color="#4292c6", edgecolor="#194569", lw=0.5)
    b3 = ax.bar(x + w, kl_req, w, label="Recompression Stress (19% B)", color="#d95f02", edgecolor="#753200", lw=0.5)
    ax.set_yscale("log")
    for bi in range(len(streams)):
        ratio = kl_req[bi] / max(kl_aod[bi], 1e-9)
        ax.text(b3[bi].get_x() + b3[bi].get_width() / 2, kl_req[bi] * 1.25, f"{ratio:.0f}×",
                ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#b3261e")
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in streams])
    ax.set_ylabel("Final-Step KL vs. Full-KV (Log Scale)")
    ax.set_ylim(2e-6, 0.12)
    ax.set_title("(a) Final-Step Distributional Drift")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.1)

    # Panel (b): Delayed needle retrieval EM across all planted blocks
    ax = axes[1]
    em_full = [s[1]["policies"]["full_kv"]["delayed_retrieval_em_mean"] for s in streams]
    em_aod = [s[1]["policies"]["streaming_single_seal_cast"]["delayed_retrieval_em_mean"] for s in streams]
    em_oe = [s[1]["policies"]["streaming_single_seal_out_err"]["delayed_retrieval_em_mean"] for s in streams]
    em_req = [s[1]["policies"]["forbidden_requantize_control"]["delayed_retrieval_em_mean"] for s in streams]
    w4 = 0.19
    ax.bar(x - 1.5 * w4, em_full, w4, label="Full-KV", color="#525252", edgecolor="#222222", lw=0.5)
    ax.bar(x - 0.5 * w4, em_aod, w4, label="Single-Seal AOD", color="#1b9e77", edgecolor="#0d4f3b", lw=0.5)
    ax.bar(x + 0.5 * w4, em_oe, w4, label="Single-Seal Current-Out", color="#4292c6", edgecolor="#194569", lw=0.5)
    ax.bar(x + 1.5 * w4, em_req, w4, label="Recompression Stress", color="#d95f02", edgecolor="#753200", lw=0.5)
    ax.text(1 + 1.5 * w4, 0.525, "0.50", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#b3261e")
    ax.text(3 - 0.5 * w4, 0.77, "0.75", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#7a4400",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82))
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in streams])
    ax.set_ylabel("Delayed Needle Retrieval EM (All Blocks)")
    ax.set_ylim(0, 1.18)
    ax.set_title("(b) Multi-Block Delayed Needle Retrieval")
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.2)

    # Panel (c): Cumulative max_b tau_b trajectory across 8x4096 boundaries
    ax = axes[2]
    b_idx = [r["boundary"] for r in q32["policies"]["streaming_single_seal_cast"]["boundary_trajectory"]]
    q_tau_aod = [r["cumulative_max_tau_cert"] for r in q32["policies"]["streaming_single_seal_cast"]["boundary_trajectory"]]
    q_tau_oe = [r["cumulative_max_tau_cert"] for r in q32["policies"]["streaming_single_seal_out_err"]["boundary_trajectory"]]
    l_tau_aod = [r["cumulative_max_tau_cert"] for r in l32["policies"]["streaming_single_seal_cast"]["boundary_trajectory"]]
    l_tau_oe = [r["cumulative_max_tau_cert"] for r in l32["policies"]["streaming_single_seal_out_err"]["boundary_trajectory"]]

    ax.plot(b_idx, q_tau_aod, "o-", color="#1b9e77", lw=1.8, ms=4.8, label="Qwen7B Single-Seal AOD")
    ax.plot(b_idx, q_tau_oe, "o--", color="#4292c6", lw=1.5, ms=4.2, label="Qwen7B Single-Seal Current-Out")
    ax.plot(b_idx, l_tau_aod, "s-", color="#08519c", lw=1.8, ms=4.8, label="Llama8B Single-Seal AOD")
    ax.plot(b_idx, l_tau_oe, "s:", color="#9e9ac8", lw=1.5, ms=4.2, label="Llama8B Single-Seal Current-Out")
    ax.set_xticks(b_idx)
    ax.set_xlabel("Sealing Boundary $k$ (4,096 Tokens / Block)")
    ax.set_ylabel(r"Running Empirical Diagnostic $\max_{b \leq k}\hat{\tau}_b^{\mathrm{emp}}$")
    ax.set_ylim(0.55, 2.02)
    ax.set_title("(c) Running Empirical Block Distortion Diagnostic")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.2)

    fig.tight_layout()
    _save(fig, "fig3_streaming_stability")


# =============================================================================
# Figure 4: Physical Memory Capacity and Runtime Trade-Offs (3 Panels)
# =============================================================================

def make_fig4_memory_runtime() -> None:
    audit = _load(P3 / "pub1_comprehensive_audit.json")["p7_systems_11item_audit"]
    cfgs = [
        ("Qwen\n4K", "p7_runtime_qwen7b_4096"),
        ("Qwen\n8K", "p7_runtime_qwen7b_8192"),
        ("Qwen\n32K", "p7_runtime_qwen7b_32768"),
        ("Llama\n4K", "p7_runtime_llama8b_4096"),
        ("Llama\n8K", "p7_runtime_llama8b_8192"),
        ("Llama\n32K", "p7_runtime_llama8b_32768"),
    ]
    x = np.arange(len(cfgs))

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.7))

    # Panel (a): Pre-decode CUDA live KV cache delta + single-layer transient buffer
    ax = axes[0]
    w = 0.34
    full_kv_mb = [audit[k]["policies"]["full_kv"]["2_cuda_live_cache_delta_mb_pre_decode"] for _, k in cfgs]
    aod_kv_mb = [audit[k]["policies"]["alloc_cast_offline_plus_online_prot"]["2_cuda_live_cache_delta_mb_pre_decode"] for _, k in cfgs]
    trans_mb = [audit[k]["policies"]["alloc_cast_offline_plus_online_prot"]["4_transient_single_layer_mb"] for _, k in cfgs]

    ax.bar(x - w / 2, full_kv_mb, w, label="Full-KV Persistent (MB)", color="#636363", edgecolor="#222222", lw=0.5)
    ax.bar(x + w / 2, aod_kv_mb, w, label="Packed AOD Persistent (MB)", color="#1b9e77", edgecolor="#0d4f3b", lw=0.5)
    ax.bar(x + w / 2, trans_mb, w, bottom=aod_kv_mb, label="+1-Layer Transient Buf.", color="#a6cee3", edgecolor="#1f78b4", lw=0.5, hatch="//")
    ax.set_yscale("log")
    for i in range(len(cfgs)):
        red = full_kv_mb[i] / max(aod_kv_mb[i], 1e-6)
        ax.text(x[i] + w / 2, (aod_kv_mb[i] + trans_mb[i]) * 1.18, f"{red:.1f}×", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#0d4f3b")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cfgs])
    ax.set_ylabel("GPU KV Memory (MB, Log Scale)")
    ax.set_ylim(25, 11000)
    ax.set_title("(a) Persistent Packed KV & Transient VRAM")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.3)

    # Panel (b): Batch-1 TPOT breakdown exposing pure-PyTorch dequant overhead
    ax = axes[1]
    w3 = 0.26
    tpot_full = [audit[k]["policies"]["full_kv"]["8b_batch1_tpot_mean_ms"] for _, k in cfgs]
    tpot_k4v2 = [audit[k]["policies"]["uniform_k4v2"]["8b_batch1_tpot_mean_ms"] for _, k in cfgs]
    deq_k4v2 = [audit[k]["policies"]["uniform_k4v2"]["8c_batch1_dequant_ms_per_tok"] for _, k in cfgs]
    tpot_aod = [audit[k]["policies"]["alloc_cast_offline_plus_online_prot"]["8b_batch1_tpot_mean_ms"] for _, k in cfgs]
    deq_aod = [audit[k]["policies"]["alloc_cast_offline_plus_online_prot"]["8c_batch1_dequant_ms_per_tok"] for _, k in cfgs]

    ax.bar(x - w3, tpot_full, w3, label="Full-KV TPOT", color="#636363", edgecolor="#222222", lw=0.5)
    ax.bar(x, [t - d for t, d in zip(tpot_k4v2, deq_k4v2)], w3, label="K4V2 Compute+Attn", color="#fdbe85", edgecolor="#8c4200", lw=0.5)
    ax.bar(x, deq_k4v2, w3, bottom=[t - d for t, d in zip(tpot_k4v2, deq_k4v2)], label="K4V2 PyTorch Unpack", color="#d95f02", edgecolor="#753200", lw=0.5)
    ax.bar(x + w3, [t - d for t, d in zip(tpot_aod, deq_aod)], w3, label="AOD Compute+Attn", color="#9ecae1", edgecolor="#084594", lw=0.5)
    ax.bar(x + w3, deq_aod, w3, bottom=[t - d for t, d in zip(tpot_aod, deq_aod)], label="AOD PyTorch Unpack", color="#08519c", edgecolor="#042b57", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cfgs])
    ax.set_ylabel("Batch-1 Decode Latency (ms / token)")
    ax.set_ylim(0, 240)
    ax.set_title("(b) Batch-1 Decode Slowdown Decomposition")
    ax.legend(loc="upper left", ncol=1, frameon=True, framealpha=0.92, fontsize=6.1)

    # Panel (c): Estimated max batch capacity vs Measured Batch-1 ratio vs Projected Aggregate Throughput
    ax = axes[2]
    cap_mult = [audit[k]["policies"]["alloc_cast_offline_plus_online_prot"]["9b_capacity_multiplier_vs_full"] for _, k in cfgs]
    b1_ratio = [audit[k]["policies"]["alloc_cast_offline_plus_online_prot"]["10b_actual_batch1_tps_ratio_vs_full"] for _, k in cfgs]
    proj_ratio = [
        audit[k]["policies"]["alloc_cast_offline_plus_online_prot"]["11_projected_max_batch_agg_tok_per_sec"]
        / audit[k]["policies"]["full_kv"]["11_projected_max_batch_agg_tok_per_sec"]
        for _, k in cfgs
    ]
    ax.bar(x - w3, cap_mult, w3, label="Estimated Max Batch (×)", color="#1b9e77", edgecolor="#0d4f3b", lw=0.5)
    ax.bar(x, proj_ratio, w3, label="Projected Agg. tok/s (×)*", color="#0b57d0", hatch="//", edgecolor="#052a63", lw=0.5)
    ax.bar(x + w3, b1_ratio, w3, label="Measured Batch-1 tok/s (×)", color="#b3261e", edgecolor="#63120e", lw=0.5)
    ax.axhline(1.0, color="#222222", ls="--", lw=0.8)
    for i in range(len(cfgs)):
        ax.text(x[i] - w3, cap_mult[i] + 0.08, f"{cap_mult[i]:.1f}×", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#0d4f3b")
        ax.text(x[i], proj_ratio[i] + 0.08, f"{proj_ratio[i]:.2f}×", ha="center", va="bottom", fontsize=6.1, color="#052a63")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cfgs])
    ax.set_ylabel("Multiplier Relative to Full-KV (1.0× = Parity)")
    ax.set_ylim(0, 6.25)
    ax.set_title("(c) Estimated Capacity vs. Measured & Projected* Rate")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.1)
    ax.text(0.02, 0.93, "*Projected = Est. MaxBatch × Measured Batch-1 tok/s", transform=ax.transAxes, fontsize=5.6, style="italic", color="#444444")

    fig.tight_layout()
    _save(fig, "fig4_memory_runtime")


# =============================================================================
# Appendix Figure 1: Precision-Isolated CUDA Layer-0 Sensitivity Sweep (2 Panels)
# =============================================================================

def make_app_fig1_sensitivity() -> None:
    cq = _load(P2 / "confound_audit_qwen7b_4k.json")["sensitivity_audit"]["by_dtype"]
    cl = _load(P2 / "confound_audit_llama8b_4k.json")["sensitivity_audit"]["by_dtype"]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    styles = [("bfloat16", "o-", "#d95f02", "bfloat16 (7b mant.)"),
              ("float16", "s--", "#0b57d0", "float16 (10b mant.)"),
              ("float32", "^:", "#1b9e77", "float32 (23b mant.)")]

    for ax, dat, title in [(axes[0], cq, "(a) Qwen2.5-7B Layer-0 Perturbation (CUDA)"),
                           (axes[1], cl, "(b) Llama-3.1-8B Layer-0 Perturbation (CUDA)")]:
        for dt, fmt, col, lab in styles:
            pts = {}
            for sw_key in ("sub_ulp_sweep", "compression_scale_sweep"):
                if sw_key in dat[dt]:
                    for r in dat[dt][sw_key]["per_layer"]["layer_0"]["eps_sweep"]:
                        pts[float(r["eps"])] = float(r["logit_linf_mean"])
            xs = sorted(pts.keys())
            ys = [pts[e] for e in xs]
            ax.loglog(xs, ys, fmt, color=col, lw=1.7, ms=4.8, label=lab)
        ax.axvline(0.1, color="#555555", ls="--", lw=0.8)
        ax.text(0.085, ax.get_ylim()[0] * 2.5, "Comp. scale →", ha="right", fontsize=6.8, color="#444444")
        ax.set_xlabel(r"Attention Output Perturbation $\epsilon = \|\Delta O_0\|_2$")
        ax.set_ylabel(r"Mean Logit Perturbation $\|\Delta z\|_\infty$")
        ax.set_title(title)
        ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    _save(fig, "app_fig1_sensitivity")


# =============================================================================
# Appendix Figure 2: 10-Way Protection, 32K Baselines, & Knapsack/Storage Audit
# =============================================================================

def make_app_fig2_baselines_protection() -> None:
    p0 = _load(P3 / "p0_pass2_audit.json")
    q32 = _load(P3 / "p1_p3_p4_qwen7b_32768.json")
    l32 = _load(P3 / "p1_p3_p4_llama8b_32768.json")

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.6))

    # Panel (a): 10-way residual protection on Qwen7B 32K (4-bit base)
    ax = axes[0]
    bkeys = ["0.25pct", "0.50pct", "1.00pct", "2.00pct"]
    xs = np.arange(len(bkeys))
    p1 = q32["p1_ten_way_protection_ablation"]["4bit"]
    curves = [
        ("no_protection", "No Protection", ":", "#444444"),
        ("combined_residual_norm_protection", "Combined Resid. Norm", "v--", "#e7298a"),
        ("recent_token_protection", "Recent Tokens", "x--", "#a65628"),
        ("attention_frequency_protection", "Attention Frequency", "s--", "#7570b3"),
        ("current_output_error_protection", "Current Output Error", "^--", "#d95f02"),
        ("cast_contribution_weighted_protection", "AOD Contrib.-Weighted", "o-", "#1b9e77"),
        ("retrospective_oracle_protection", "Retrospective Oracle", "D:", "#0b57d0"),
    ]
    for sk, lab, fmt, col in curves:
        ys = [p1[bk][sk]["dH_mean"] for bk in bkeys]
        ax.plot(xs, ys, fmt, color=col, lw=1.9 if "cast" in sk else 1.25, ms=4.6, label=lab)
    ax.set_xticks(xs)
    ax.set_xticklabels(["+0.25%", "+0.50%", "+1.00%", "+2.00%"])
    ax.set_xlabel("Extra BF16 Protection Budget (% Full KV)")
    ax.set_ylabel(r"Held-Out AOD $d_H$ (Lower Better)")
    ax.set_title("(a) 10-Way Protection: Qwen7B 32K (4-bit)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.16), frameon=True, framealpha=0.94, fontsize=6.1)

    # Panel (b): 32K Offline Contemporary Baselines (25% B)
    ax = axes[1]
    b_items = [
        ("KVQuant-\nstyle*", q32["p4_contemporary_baselines"]["kvquant_3bit_post_rope_approx"]["test_dH_256_mean"],
         l32["p4_contemporary_baselines"]["kvquant_3bit_post_rope_approx"]["test_dH_256_mean"]),
        ("MiKV-\nstyle", q32["p4_contemporary_baselines"]["mikv_25pct_faithful"]["test_dH_256_mean"],
         l32["p4_contemporary_baselines"]["mikv_25pct_faithful"]["test_dH_256_mean"]),
        ("AATC-\nstyle", q32["p4_contemporary_baselines"]["aatc_whitened_3bit"]["test_dH_256_mean"],
         l32["p4_contemporary_baselines"]["aatc_whitened_3bit"]["test_dH_256_mean"]),
        ("ReadKV-\nstyle*", q32["p4_contemporary_baselines"]["readkv_progressive_sim"]["test_dH_256_mean"],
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
    ax.bar(xb - wb / 2, [r[1] for r in b_items], wb, label="Qwen2.5-7B 32K", color="#d95f02", edgecolor="#662900", lw=0.45)
    ax.bar(xb + wb / 2, [r[2] for r in b_items], wb, label="Llama-3.1-8B 32K", color="#0b57d0", edgecolor="#052a63", lw=0.45)
    ax.set_yscale("log")
    ax.set_xticks(xb)
    ax.set_xticklabels([r[0] for r in b_items], fontsize=6.2)
    ax.set_ylabel(r"Held-Out AOD $d_H$ (Log Scale, Lower Better)")
    ax.set_ylim(0.015, 14.0)
    ax.set_title("(b) 32K Offline Baselines (*Approx./Sim.)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.5)

    # Panel (c): Knapsack Exactness & Dense-vs-Packed VRAM Comparison
    ax = axes[2]
    ce1 = p0["p0_5_mckp_optimality_audit"]["counterexample_1_lp_dominated_interior"]
    ce2 = p0["p0_5_mckp_optimality_audit"]["counterexample_2_hull_boundary_packing"]
    p2_vram = p0["p0_1_raw_metric_and_sig_audit"]["reproduced_runs"]["inference_llama8b_32768_k020.json"]["working_vs_packed_bytes_prompt0"]["cast_observability_alloc"]
    labels_c = ["MCKP CE1\n(Interior)", "MCKP CE2\n(Packing)", "Llama 32K\nVRAM (GiB)"]
    old_v = [ce1["hull_greedy_risk"], ce2["hull_greedy_risk"], p2_vram["pytorch_working_kv_bytes"] / (1024**3)]
    new_v = [ce1["exact_dp_risk"], ce2["exact_dp_risk"], p2_vram["packed_logical_bytes"] / (1024**3)]
    xc = np.arange(len(labels_c))
    wc = 0.34
    b_o = ax.bar(xc - wc / 2, old_v, wc, label="Hull Greedy / Unpacked Cache", color="#d95f02", edgecolor="#662900", lw=0.5)
    ax.bar(xc + wc / 2, new_v, wc, label="Exact DP / Physically Packed", color="#1b9e77", edgecolor="#0d4f3b", lw=0.5)
    annots = [f"+{ce1['greedy_suboptimality_gap_pct']:.1f}%", f"+{ce2['greedy_suboptimality_gap_pct']:.1f}%", f"{p2_vram['working_to_packed_ratio']:.2f}×"]
    for bi in range(3):
        ax.text(b_o[bi].get_x() + b_o[bi].get_width() / 2, old_v[bi] + 0.4, annots[bi],
                ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#b3261e")
    ax.set_xticks(xc)
    ax.set_xticklabels(labels_c)
    ax.set_ylabel("Objective Risk / Allocated VRAM (GiB)")
    ax.set_ylim(0, 26.0)
    ax.set_title("(c) Knapsack Exactness & Packed Storage")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.3)

    fig.tight_layout()
    _save(fig, "app_fig2_baselines_protection")


def main() -> None:
    make_fig1_hidden_mass()
    make_fig2_aod_efficacy()
    make_fig3_streaming()
    make_fig4_memory_runtime()
    make_app_fig1_sensitivity()
    make_app_fig2_baselines_protection()


if __name__ == "__main__":
    main()
