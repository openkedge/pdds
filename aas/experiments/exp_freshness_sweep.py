"""RQ1 Experiment: Temporal Freshness and Completion-Aware JIT Scheduling."""
from __future__ import annotations
import argparse
import os
import time
from aas.model import ASPProblem, Obligation, AssuranceOperation, ResourceBudgets, TemporalConstraints
from experiments.accounting import EvaluationMode, TrialOutcome
from experiments.scenarios.benchmark import generate_benchmark_instance
from experiments.scenarios.common import ScenarioInstance, FAULT_DOMAINS
from experiments.baselines.policy_runner import run_trial
from experiments.runner import export_outcomes_to_csv, export_outcomes_to_json, RESULTS_RAW_DIR


def generate_adversarial_concurrency_instance(seed: int = 5000) -> ScenarioInstance:
    """Generate the adversarial concurrency test case:
    Two independent 1.0-second operations with K_max = 1.
    Authoritative scheduler must recognize the sequential schedule as feasible.
    """
    obls = {
        "obl_adv_1": Obligation(
            id="obl_adv_1",
            predicate="p1 == true",
            accepted_evidence_classes=frozenset(["ev1"]),
            quorum_cardinality=1,
            efd_threshold=1,
            freshness_lifetime=2.5,
        ),
        "obl_adv_2": Obligation(
            id="obl_adv_2",
            predicate="p2 == true",
            accepted_evidence_classes=frozenset(["ev2"]),
            quorum_cardinality=1,
            efd_threshold=1,
            freshness_lifetime=2.5,
        ),
    }

    ops = {
        "op_adv_1": AssuranceOperation(
            id="op_adv_1",
            nominal_latency=1.0,
            conservative_latency=1.0,
            evidence_lifetime=2.5,
            cost=0.01,
            exposure_set=frozenset(["FD_NET_BACKBONE"]),
            coverage=frozenset([("obl_adv_1", "ev1")]),
        ),
        "op_adv_2": AssuranceOperation(
            id="op_adv_2",
            nominal_latency=1.0,
            conservative_latency=1.0,
            evidence_lifetime=2.5,
            cost=0.01,
            exposure_set=frozenset(["FD_HOST_IPMI"]),
            coverage=frozenset([("obl_adv_2", "ev2")]),
        ),
    }

    tc = TemporalConstraints(
        t0=0.0,
        t_dead=10.0,
        delta_exec=0.2,
        delta_disp=0.05,
        delta_verify=0.05,
        delta_mint=0.05,
        epsilon_skew=0.01,
        epsilon_guard=0.05,
        grid_step=0.1,
    )

    budgets = ResourceBudgets(
        cost_budget=1.00,
        max_latency=10.0,
        token_budget=10000,
        risk_budget=1.0,
        k_max=1,  # Strictly serialized concurrency!
    )

    problem = ASPProblem(
        obligations=obls,
        operations=ops,
        fault_domains=FAULT_DOMAINS,
        budgets=budgets,
        temporal=tc,
    )

    return ScenarioInstance(
        scenario_id="adversarial_concurrency_kmax1",
        scenario_type="ADVERSARIAL_CONCURRENCY",
        instance_index=0,
        seed=seed,
        problem=problem,
    )


def run_freshness_sweep(
    instances_per_point: int = 15,
    base_seed: int = 2000,
) -> list[TrialOutcome]:
    """Execute evidence freshness lifetime sweep across multiple scales."""
    freshness_scales = [0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0]
    policies = [
        "B1_SERIAL_FORWARD",
        "B3_STATIC_PARALLEL",
        "B5_CONSTRAINT_FORWARD",
        "B4_FULL_AAS",
    ]

    outcomes: list[TrialOutcome] = []
    print(f"============================================================")
    print(f"RQ1: TEMPORAL FRESHNESS SWEEP (Lifetimes: {freshness_scales})")
    print(f"Policies: {policies}")
    print(f"============================================================")

    # 1. Sweep over freshness scaling factor
    for scale in freshness_scales:
        print(f"\nEvaluating Freshness Lifetime Scale: {scale}x")
        for i in range(instances_per_point):
            seed = base_seed + int(scale * 100) + i
            # Generate postgres instance with given freshness scale
            inst = generate_benchmark_instance(
                scenario_type="postgres",
                seed=seed,
                instance_index=i,
                freshness_scale=scale,
                inject_faults=False,  # Isolate temporal effects from fault refutations
            )
            for pol in policies:
                oc = run_trial(
                    instance=inst,
                    policy_name=pol,
                    evaluation_mode=EvaluationMode.MODE_A_RETROSPECTIVE,
                    experiment_id="rq1_freshness_sweep",
                )
                outcomes.append(oc)

    # 2. Adversarial concurrency test case: K_max = 1
    print("\nEvaluating Adversarial Concurrency Test Case (K_max = 1)...")
    adv_inst = generate_adversarial_concurrency_instance(seed=base_seed)
    for pol in policies:
        oc = run_trial(
            instance=adv_inst,
            policy_name=pol,
            evaluation_mode=EvaluationMode.MODE_A_RETROSPECTIVE,
            experiment_id="rq1_adversarial_concurrency",
        )
        outcomes.append(oc)
        print(f"  [{pol}] Admitted: {oc.is_admitted}, Primary: {oc.primary_category.value}, Latency: {oc.execution_latency:.2f}s")

    # Export raw results
    csv_path = os.path.join(RESULTS_RAW_DIR, "rq1_freshness_sweep.csv")
    json_path = os.path.join(RESULTS_RAW_DIR, "rq1_freshness_sweep.json")
    export_outcomes_to_csv(outcomes, csv_path)
    export_outcomes_to_json(outcomes, json_path)
    print(f"\nFreshness sweep complete. Saved {len(outcomes)} trials to {csv_path}")

    return outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RQ1 Freshness Sweep")
    parser.add_argument("--instances", type=int, default=15, help="Instances per sweep point (default 15)")
    parser.add_argument("--seed", type=int, default=2000, help="Base random seed")
    args = parser.parse_args()

    run_freshness_sweep(instances_per_point=args.instances, base_seed=args.seed)
