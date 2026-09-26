"""Ablation Studies (Section 14).

Isolates and evaluates each individual AAS component:
- Ablation A: No EFD-aware selection
- Ablation B: No JIT scheduling
- Ablation C: No adaptive repair
- Ablation D: No receipt reuse
- Ablation E: No assignment-aware conflict refinement (Structural cuts only)
- Ablation F: Greedy-only witness selection
- Ablation G: Full AAS
"""
from __future__ import annotations
import argparse
import os
import time
from experiments.accounting import EvaluationMode, TrialOutcome
from experiments.scenarios.benchmark import generate_full_workload_suite
from experiments.baselines.policy_runner import run_trial
from experiments.runner import export_outcomes_to_csv, export_outcomes_to_json, RESULTS_RAW_DIR


def run_ablation_studies(
    total_instances: int = 60,
    base_seed: int = 6000,
) -> list[TrialOutcome]:
    """Execute systematic single-factor ablation study."""
    ablation_policies = [
        ("A_NO_EFD_SELECTION", "B2_GREEDY_PORTFOLIO"),
        ("B_NO_JIT_SCHEDULING", "B5_CONSTRAINT_FORWARD"),
        ("C_NO_ADAPTIVE_REPAIR", "B3_STATIC_PARALLEL"),
        ("D_NO_RECEIPT_REUSE", "B8_RESYNTHESIS"),
        ("E_SEPARATE_SCHED_NO_REFINEMENT", "B6_SEPARATE_SCHED"),
        ("F_GREEDY_FORWARD", "B1_SERIAL_FORWARD"),
        ("G_FULL_AAS", "B4_FULL_AAS"),
    ]

    print(f"============================================================")
    print(f"SECTION 14: SYSTEMATIC ABLATION STUDIES ({total_instances} instances)")
    print(f"Ablations: {[a[0] for a in ablation_policies]}")
    print(f"============================================================")

    workload = generate_full_workload_suite(total_instances=total_instances, base_seed=base_seed)
    outcomes: list[TrialOutcome] = []

    for abl_label, pol_name in ablation_policies:
        print(f"\nRunning Ablation: {abl_label} (underlying policy: {pol_name})...")
        for inst in workload:
            oc = run_trial(
                instance=inst,
                policy_name=pol_name,
                evaluation_mode=EvaluationMode.MODE_A_RETROSPECTIVE,
                experiment_id=f"ablation_{abl_label}",
            )
            # Tag with ablation label
            oc_dict = oc.model_dump()
            oc_dict["policy_name"] = abl_label
            outcomes.append(TrialOutcome(**oc_dict))

    csv_path = os.path.join(RESULTS_RAW_DIR, "ablations.csv")
    json_path = os.path.join(RESULTS_RAW_DIR, "ablations.json")
    export_outcomes_to_csv(outcomes, csv_path)
    export_outcomes_to_json(outcomes, json_path)
    print(f"\nAblation studies complete. Saved {len(outcomes)} trials to: {csv_path}")

    return outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Section 14 Ablations")
    parser.add_argument("--trials", type=int, default=60, help="Total instances (default 60)")
    parser.add_argument("--seed", type=int, default=6000, help="Base random seed")
    args = parser.parse_args()

    run_ablation_studies(total_instances=args.trials, base_seed=args.seed)
