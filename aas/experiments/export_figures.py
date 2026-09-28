"""Publication Figure Generator for AAS Experimental Evaluation."""
from __future__ import annotations
import os
import shutil
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Publication style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
})

MANUSCRIPT_FIG_DIR = "/Users/joehe/openkedge/assuarnce/aas/figures"
AAS_FIG_DIR = "/Users/joehe/openkedge/pdds/aas/experiments/results/figures"


def save_plot(fig: plt.Figure, base_filename: str) -> None:
    for d in [AAS_FIG_DIR, MANUSCRIPT_FIG_DIR]:
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, f"{base_filename}.png"), dpi=300, bbox_inches="tight")
        fig.savefig(os.path.join(d, f"{base_filename}.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_freshness_sweep(csv_path: str) -> None:
    """RQ1: Freshness Lifetime vs Valid Admission Rate & Staleness."""
    if not os.path.exists(csv_path):
        return
    df = pd.read_csv(csv_path)
    # Exclude adversarial concurrency for the parametric sweep plot
    df_sweep = df[df["experiment_id"] == "rq1_freshness_sweep"]
    if len(df_sweep) == 0:
        return

    # Extract scale from seed: seed = base_seed + int(scale * 100) + i
    # We can group by policy and instance_index or reconstruct scale
    scales = [0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0]
    instances_per_point = len(df_sweep) // (len(scales) * 4)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    policies = ["B1_SERIAL_FORWARD", "B3_STATIC_PARALLEL", "B5_CONSTRAINT_FORWARD", "B4_FULL_AAS"]
    labels = {
        "B1_SERIAL_FORWARD": "B1: Serial Forward",
        "B3_STATIC_PARALLEL": "B3: Static Parallel",
        "B5_CONSTRAINT_FORWARD": "B5: Constraint Forward",
        "B4_FULL_AAS": "B4: AAS (Proposed)",
    }
    colors = {
        "B1_SERIAL_FORWARD": "#e74c3c",
        "B3_STATIC_PARALLEL": "#e67e22",
        "B5_CONSTRAINT_FORWARD": "#3498db",
        "B4_FULL_AAS": "#2ecc71",
    }
    markers = {
        "B1_SERIAL_FORWARD": "o",
        "B3_STATIC_PARALLEL": "s",
        "B5_CONSTRAINT_FORWARD": "^",
        "B4_FULL_AAS": "D",
    }

    # Group by seed range to map back to scale
    for pol in policies:
        pdf = df_sweep[df_sweep["policy_name"] == pol]
        rates = []
        lats = []
        for s in scales:
            base_s = 2000 + int(s * 100)
            sub = pdf[(pdf["seed"] >= base_s) & (pdf["seed"] < base_s + instances_per_point)]
            if len(sub) > 0:
                adm_rate = (sub["primary_category"] == "VALID_ADMISSION").mean() * 100.0
                mean_lat = sub["execution_latency"].mean()
                rates.append(adm_rate)
                lats.append(mean_lat)
            else:
                rates.append(np.nan)
                lats.append(np.nan)

        ax1.plot(scales, rates, marker=markers[pol], color=colors[pol], label=labels[pol])
        ax2.plot(scales, lats, marker=markers[pol], color=colors[pol], label=labels[pol])

    ax1.set_xlabel("Evidence Freshness Lifetime Scale factor (x)")
    ax1.set_ylabel("Valid Admission Rate (%)")
    ax1.set_title("(a) Admission Rate vs Freshness Lifetime")
    ax1.set_ylim(-5, 105)
    ax1.legend(loc="lower right")

    ax2.set_xlabel("Evidence Freshness Lifetime Scale factor (x)")
    ax2.set_ylabel("Mean Execution Latency (s)")
    ax2.set_title("(b) Latency vs Freshness Lifetime")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    save_plot(fig, "fig1_freshness_vs_latency")
    print("Generated fig1_freshness_vs_latency")


def plot_efd_frontier(csv_path: str) -> None:
    """RQ2: Epistemic Diversity Threshold kappa_E vs Cost and Correlated Failures."""
    if not os.path.exists(csv_path):
        return
    df = pd.read_csv(csv_path)
    if len(df) == 0:
        return

    kappas = [1, 2, 3]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    pols = ["B2_GREEDY_PORTFOLIO", "B4_FULL_AAS", "B7_EXACT_ORACLE"]
    labels = {
        "B2_GREEDY_PORTFOLIO": "B2: Greedy Portfolio",
        "B4_FULL_AAS": "B4: AAS (Proposed)",
        "B7_EXACT_ORACLE": "B7: Exact Oracle",
    }
    colors = {
        "B2_GREEDY_PORTFOLIO": "#e74c3c",
        "B4_FULL_AAS": "#2ecc71",
        "B7_EXACT_ORACLE": "#9b59b6",
    }

    for pol in pols:
        pdf = df[df["policy_name"] == pol]
        costs = []
        failures = []
        for k in kappas:
            sub = pdf[pdf["experiment_id"] == f"rq2_efd_sweep_kappa_{k}"]
            if len(sub) > 0:
                mean_cost = sub["total_cost"].mean()
                corr_pct = (sub["primary_category"] == "CORRELATED_FAILURE").mean() * 100.0
                costs.append(mean_cost)
                failures.append(corr_pct)
            else:
                costs.append(np.nan)
                failures.append(np.nan)

        ax1.plot(kappas, costs, marker="o", color=colors[pol], label=labels[pol])
        ax2.plot(kappas, failures, marker="s", color=colors[pol], label=labels[pol])

    ax1.set_xlabel(r"Epistemic Diversity Threshold ($\kappa_E$)")
    ax1.set_ylabel("Mean Financial Cost ($)")
    ax1.set_title("(a) Verification Cost vs Diversity Cut")
    ax1.set_xticks(kappas)
    ax1.legend(loc="upper left")

    ax2.set_xlabel(r"Epistemic Diversity Threshold ($\kappa_E$)")
    ax2.set_ylabel("Correlated Failure Rate (%)")
    ax2.set_title("(b) Correlated Failures under Fault Injection")
    ax2.set_xticks(kappas)
    ax2.set_ylim(-5, 105)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    save_plot(fig, "fig2_efd_cost_frontier")
    print("Generated fig2_efd_cost_frontier")


def plot_repair_vs_resynthesis(csv_path: str) -> None:
    """RQ4: Incremental Repair vs Full Resynthesis (Cost, Latency, Receipt Reuse)."""
    if not os.path.exists(csv_path):
        return
    df = pd.read_csv(csv_path)
    if len(df) == 0:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

    # These bars include attempts that did not achieve admission.
    categories = ["AAS Incremental Repair", "Full Resynthesis"]
    mean_times = [df["aas_replan_time_ms"].mean(), df["resynth_time_ms"].mean()]
    mean_costs = [df["aas_cost"].mean(), df["resynth_cost"].mean()]

    bars1 = ax1.bar(categories, mean_times, color=["#2ecc71", "#e74c3c"], width=0.5)
    ax1.set_ylabel("Replan Time (ms)")
    ax1.set_title("(a) Replanning Latency")
    for b in bars1:
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.1, f"{b.get_height():.2f}ms", ha="center", va="bottom")

    bars2 = ax2.bar(categories, mean_costs, color=["#2ecc71", "#e67e22"], width=0.5)
    ax2.set_ylabel("Mean Cost of Attempted Plans ($)")
    ax2.set_title("(b) Attempted-Plan Cost (Triggered Admissions: 0/14)")
    for b in bars2:
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.005, f"${b.get_height():.3f}", ha="center", va="bottom")

    fig.tight_layout()
    save_plot(fig, "fig3_repair_vs_resynthesis")
    print("Generated fig3_repair_vs_resynthesis")


def plot_optimality_gap(csv_path: str) -> None:
    """RQ3: Show convergence and cost agreement without hiding missing plans."""
    if not os.path.exists(csv_path):
        return
    df = pd.read_csv(csv_path)
    if df.empty:
        return

    matched = df[(df["oracle_status"] == "OPTIMAL") & (df["aas_status"] == "OPTIMAL") & (df["optimality_gap_pct"].abs() < 1e-9)]
    missed = df[(df["oracle_status"] == "OPTIMAL") & (df["aas_status"] != "OPTIMAL")]
    other = len(df) - len(matched) - len(missed)
    labels = ["Cost matches oracle", "No plan; oracle feasible", "Other outcomes"]
    counts = [len(matched), len(missed), other]

    fig, ax = plt.subplots(figsize=(5.5, 2.35))
    ax.barh([2, 1, 0], counts, color=["#187a69", "#b74736", "#69788c"], height=0.55)
    ax.set_yticks([2, 1, 0], labels)
    ax.set_xlim(0, max(len(df) + 1, 2))
    ax.set_xlabel("Instances")
    ax.set_title(f"Exact-oracle comparison (N = {len(df)})")
    for y, count in zip([2, 1, 0], counts):
        ax.text(count + 0.2, y, str(count), va="center")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    fig.tight_layout()
    save_plot(fig, "fig4_optimality_gap")
    print("Generated fig4_optimality_gap")


def plot_solver_scaling(csv_path: str) -> None:
    """RQ6: Master ILP & Solver Wallclock Scaling."""
    if not os.path.exists(csv_path):
        return
    df = pd.read_csv(csv_path)
    if len(df) == 0:
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(df["num_operations"], df["mean_solver_time_ms"], marker="o", color="#2ecc71", label="Mean Solve Time")
    ax.plot(df["num_operations"], df["p95_solver_time_ms"], marker="s", linestyle="--", color="#e67e22", label="p95 Solve Time")
    ax.set_xlabel(r"Number of Operations in Problem ($|\mathcal{A}|$)")
    ax.set_ylabel("Solver Wallclock Time (ms)")
    ax.set_title("AAS Decomposition Solver Scaling with Problem Size")
    ax.legend(loc="upper left")

    fig.tight_layout()
    save_plot(fig, "fig5_solver_scaling")
    print("Generated fig5_solver_scaling")


def plot_ablation_waterfall(csv_path: str) -> None:
    """Section 14: Ablation Study Comparison."""
    if not os.path.exists(csv_path):
        return
    df = pd.read_csv(csv_path)
    if len(df) == 0:
        return

    fig, ax = plt.subplots(figsize=(9, 4.5))
    pols = df["policy_name"].unique()
    admissions = []
    labels = []

    for p in pols:
        sub = df[df["policy_name"] == p]
        adm_pct = (sub["primary_category"] == "VALID_ADMISSION").mean() * 100.0
        admissions.append(adm_pct)
        # Cleaner label
        lbl = p.replace("A_", "A: ").replace("B_", "B: ").replace("C_", "C: ").replace("D_", "D: ").replace("E_", "E: ").replace("F_", "F: ").replace("G_", "G: ")
        labels.append(lbl)

    colors = ["#e74c3c" if a < 80 else "#2ecc71" for a in admissions]
    bars = ax.barh(labels, admissions, color=colors, height=0.6)
    ax.set_xlabel("Valid Admission Rate (%)")
    ax.set_xlim(0, 105)
    ax.set_title("Ablation Study: Contribution of AAS Components")

    for b in bars:
        w = b.get_width()
        ax.text(w + 1.0, b.get_y() + b.get_height()/2, f"{w:.1f}%", va="center")

    fig.tight_layout()
    save_plot(fig, "fig6_ablation_waterfall")
    print("Generated fig6_ablation_waterfall")


def plot_paired_sensitivity(csv_path: str) -> None:
    """Plot matched RQ1/RQ2 studies using the explicit parameter column."""
    df = pd.read_csv(csv_path)
    fresh = df[df["study"] == "freshness"]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for policy, label, color in (
        ("B5_CONSTRAINT_FORWARD", "Constraint-aware forward", "#b74736"),
        ("B4_FULL_AAS", "AAS", "#187a69"),
    ):
        part = fresh[fresh["policy"] == policy]
        rates = part.groupby("parameter")["admitted"].mean() * 100
        ax.plot(rates.index, rates.values, marker="o", color=color, label=label)
    ax.set(xlabel="Evidence lifetime scale", ylabel="Valid admission (%)", ylim=(-5, 105))
    ax.legend()
    fig.tight_layout()
    save_plot(fig, "fig1_freshness_vs_latency")

    diversity = df[df["study"] == "diversity"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.7))
    for policy, label, color in (
        ("B2_GREEDY_PORTFOLIO", "Greedy cost", "#b74736"),
        ("B4_FULL_AAS", "AAS", "#187a69"),
    ):
        part = diversity[diversity["policy"] == policy]
        grouped = part.groupby("parameter")
        ax1.plot(grouped["admitted"].mean().index, grouped["admitted"].mean().values * 100,
                 marker="o", color=color, label=label)
        ax2.plot(grouped["attempted_cost"].mean().index, grouped["attempted_cost"].mean().values,
                 marker="s", color=color, label=label)
    ax1.set(xlabel=r"Required diversity $\kappa_E$", ylabel="Valid admission (%)", xticks=[1, 2, 3], ylim=(-5, 105))
    ax2.set(xlabel=r"Required diversity $\kappa_E$", ylabel="Mean attempted cost ($)", xticks=[1, 2, 3])
    for axis in (ax1, ax2):
        axis.axvspan(2.5, 3.35, color="#f3e6da", alpha=0.65, zorder=0)
    ax1.text(3, 0.94, "infeasible\nfor 2-of-q", ha="center", va="top",
             transform=ax1.get_xaxis_transform(), fontsize=8)
    ax1.legend()
    fig.tight_layout()
    save_plot(fig, "fig2_efd_cost_frontier")


def plot_postfix_repair(csv_path: str) -> None:
    df = pd.read_csv(csv_path)
    labels = ["Receipt reuse", "Full resynthesis"]
    colors = ["#187a69", "#b74736"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.7))
    ax1.bar(labels, [df["aas_replan_time_ms"].mean(), df["resynth_replan_time_ms"].mean()], color=colors)
    ax1.set_ylabel("Mean repair computation (ms)")
    ax2.bar(labels, [df["aas_cost"].mean(), df["resynth_cost"].mean()], color=colors)
    ax2.set_ylabel("Mean committed cost ($)")
    fig.tight_layout()
    save_plot(fig, "fig3_repair_vs_resynthesis")


def generate_all_figures() -> None:
    raw_dir = "/Users/joehe/openkedge/pdds/aas/experiments/results/raw"
    plot_paired_sensitivity(os.path.join(raw_dir, "paired_sensitivity.csv"))
    plot_postfix_repair(os.path.join(raw_dir, "rq4_adaptive_repair_postfix.csv"))
    plot_optimality_gap(os.path.join(raw_dir, "rq3_optimality_gap.csv"))
    plot_solver_scaling(os.path.join(raw_dir, "rq6_scalability.csv"))
    plot_ablation_waterfall(os.path.join(raw_dir, "ablations.csv"))


if __name__ == "__main__":
    generate_all_figures()
