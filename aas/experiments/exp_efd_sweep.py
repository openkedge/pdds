"""RQ2 Experiment: Epistemic Fault Domain Diversity and Cost Frontier."""
from __future__ import annotations
import argparse
import os
from experiments.accounting import EvaluationMode, TrialOutcome
from experiments.scenarios.benchmark import generate_benchmark_instance
from experiments.baselines.policy_runner import run_trial
from experiments.runner import export_outcomes_to_csv, export_outcomes_to_json, RESULTS_RAW_DIR


def run_efd_sweep(
    instances_per_point: int = 20,
    base_seed: int = 3000,
) -> list[TrialOutcome]:
    """Sweep required epistemic diversity threshold kappa_E in {1, 2, 3}."""
    kappa_values = [1, 2, 3]
    scenarios = ["postgres", "kubernetes", "iam"]
    policies = [
        "B2_GREEDY_PORTFOLIO",
        "B4_FULL_AAS",
        "B7_EXACT_ORACLE",
    ]

    outcomes: list[TrialOutcome] = []
    print(f"============================================================")
    print(f"RQ2: EPISTEMIC FAULT DIVERSITY SWEEP (kappa_E in {kappa_values})")
    print(f"Scenarios: {scenarios}")
    print(f"Policies: {policies}")
    print(f"============================================================")

    for kappa in kappa_values:
        print(f"\nEvaluating Diversity Threshold kappa_E = {kappa}...")
        for sc in scenarios:
            for i in range(instances_per_point):
                seed = base_seed + kappa * 1000 + i
                inst = generate_benchmark_instance(
                    scenario_type=sc,
                    seed=seed,
                    instance_index=i,
                    kappa_E_target=kappa,
                    inject_faults=True,  # Injected domain faults trigger correlated failures!
                )
                for pol in policies:
                    oc = run_trial(
                        instance=inst,
                        policy_name=pol,
                        evaluation_mode=EvaluationMode.MODE_A_RETROSPECTIVE,
                        experiment_id=f"rq2_efd_sweep_kappa_{kappa}",
                    )
                    outcomes.append(oc)

    csv_path = os.path.join(RESULTS_RAW_DIR, "rq2_efd_sweep.csv")
    json_path = os.path.join(RESULTS_RAW_DIR, "rq2_efd_sweep.json")
    export_outcomes_to_csv(outcomes, csv_path)
    export_outcomes_to_json(outcomes, json_path)
    print(f"\nEFD diversity sweep complete. Saved {len(outcomes)} trials to {csv_path}")

    return outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RQ2 EFD Diversity Sweep")
    parser.add_argument("--instances", type=int, default=20, help="Instances per scenario per kappa (default 20)")
    parser.add_argument("--seed", type=int, default=3000, help="Base random seed")
    args = parser.parse_args()

    run_efd_sweep(instances_per_point=args.instances, base_seed=args.seed)
