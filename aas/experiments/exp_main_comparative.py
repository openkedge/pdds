"""Main Comparative Evaluation (Section 8 & Section 9 Benchmark).

Compares B1 Serial Forward, B2 Greedy Cost Portfolio, B3 Static Parallel,
B4 Full AAS, B5 Constraint-Aware Forward, and B6 Separate Scheduling
across PostgreSQL, Kubernetes, and Cloud IAM scenarios under Mode A and Mode B.
"""
from __future__ import annotations
import argparse
import sys
from experiments.accounting import EvaluationMode
from experiments.scenarios.benchmark import generate_full_workload_suite
from experiments.runner import run_experiment_batch


def run_main_comparative(
    total_instances: int = 120,
    base_seed: int = 1000,
    run_mode_b: bool = True,
    policies: list[str] | None = None,
) -> None:
    if policies is None:
        policies = [
            "B1_SERIAL_FORWARD",
            "B2_GREEDY_PORTFOLIO",
            "B3_STATIC_PARALLEL",
            "B4_FULL_AAS",
            "B5_CONSTRAINT_FORWARD",
            "B6_SEPARATE_SCHED",
        ]

    print(f"============================================================")
    print(f"MAIN COMPARATIVE BENCHMARK: {total_instances} INSTANCES ({total_instances//3} per scenario)")
    print(f"Policies: {policies}")
    print(f"============================================================")

    # 1. Generate workload
    workload = generate_full_workload_suite(total_instances=total_instances, base_seed=base_seed)

    # 2. Run Mode A (Retrospective Evaluation)
    print("\n--- RUNNING MODE A: RETROSPECTIVE SCHEDULER EVALUATION ---")
    outcomes_mode_a = run_experiment_batch(
        instances=workload,
        policies=policies,
        evaluation_mode=EvaluationMode.MODE_A_RETROSPECTIVE,
        experiment_id="main_comparative_mode_a",
        output_prefix=f"main_comparative_{total_instances}inst",
        verbose=True,
    )

    # 3. Run Mode B (Enforced CAC Gateway)
    if run_mode_b:
        print("\n--- RUNNING MODE B: ENFORCED CAC GATEWAY BOUNDARY ---")
        outcomes_mode_b = run_experiment_batch(
            instances=workload,
            policies=policies,
            evaluation_mode=EvaluationMode.MODE_B_ENFORCED_GATEWAY,
            experiment_id="main_comparative_mode_b",
            output_prefix=f"main_comparative_{total_instances}inst",
            verbose=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Main Comparative Evaluation")
    parser.add_argument("--trials", type=int, default=120, help="Total instances across 3 scenarios (default 120)")
    parser.add_argument("--seed", type=int, default=1000, help="Base random seed")
    parser.add_argument("--no-mode-b", action="store_true", help="Skip Mode B")
    args = parser.parse_args()

    run_main_comparative(
        total_instances=args.trials,
        base_seed=args.seed,
        run_mode_b=not args.no_mode_b,
    )
