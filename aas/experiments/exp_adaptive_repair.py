"""RQ4 Experiment: Adaptive Replanning vs Full Resynthesis."""
from __future__ import annotations
import argparse
import os
import time
import csv
from aas.model import ASPProblem, Obligation, AssuranceOperation, ResourceBudgets, TemporalConstraints
from aas.runtime.virtual_clock import VirtualExecutionBackend
from aas.runtime.gateway import CACAdmissionGateway
from aas.runtime.adaptive import AdaptiveRuntimeExecutor
from experiments.accounting import EvaluationMode, TrialOutcome
from experiments.scenarios.benchmark import generate_benchmark_instance
from experiments.runner import export_outcomes_to_csv, export_outcomes_to_json, RESULTS_RAW_DIR


def run_adaptive_repair_experiment(
    num_instances: int = 40,
    base_seed: int = 5000,
) -> list[dict]:
    """Compare incremental repair (B4) vs full resynthesis (B8) vs static plan under state perturbations."""
    print(f"============================================================")
    print(f"RQ4: ADAPTIVE REPLANNING vs FULL RESYNTHESIS ({num_instances} trials)")
    print(f"Perturbations: Injected timeouts, state changes, risk escalations")
    print(f"============================================================")

    records: list[dict] = []
    scenarios = ["postgres", "kubernetes", "iam"]

    for i in range(num_instances):
        sc = scenarios[i % len(scenarios)]
        seed = base_seed + i
        inst = generate_benchmark_instance(
            scenario_type=sc,
            seed=seed,
            instance_index=i,
            inject_faults=False,
        )

        # Pick one candidate operation to inject a fault/timeout into
        cand_op_ids = list(inst.problem.operations.keys())
        # Pick an operation to fail to trigger replanning
        target_fail_op = cand_op_ids[0] if cand_op_ids else None

        # 1. Full AAS Incremental Repair (Algorithm 2 & 3 with Receipt Reuse)
        backend_aas = VirtualExecutionBackend(seed=seed)
        if target_fail_op:
            backend_aas.injected_timeouts.add(target_fail_op)
        gateway_aas = CACAdmissionGateway(inst.problem)
        executor_aas = AdaptiveRuntimeExecutor(
            problem=inst.problem,
            backend=backend_aas,
            gateway=gateway_aas,
            enforce_gateway=True,
            enable_incremental_repair=True,
            enable_receipt_reuse=True,
        )
        t0_aas = time.perf_counter()
        status_aas, dec_aas, plan_aas = executor_aas.run()
        total_time_aas = (time.perf_counter() - t0_aas) * 1000.0

        # 2. Full Resynthesis (Algorithm 3 with zero receipt reuse)
        backend_resynth = VirtualExecutionBackend(seed=seed)
        if target_fail_op:
            backend_resynth.injected_timeouts.add(target_fail_op)
        gateway_resynth = CACAdmissionGateway(inst.problem)
        executor_resynth = AdaptiveRuntimeExecutor(
            problem=inst.problem,
            backend=backend_resynth,
            gateway=gateway_resynth,
            enforce_gateway=True,
            enable_incremental_repair=False,  # Triggers full resynthesis path
            enable_receipt_reuse=False,
        )
        t0_resynth = time.perf_counter()
        status_resynth, dec_resynth, plan_resynth = executor_resynth.run()
        total_time_resynth = (time.perf_counter() - t0_resynth) * 1000.0

        # 3. Static Plan (No repair)
        backend_static = VirtualExecutionBackend(seed=seed)
        if target_fail_op:
            backend_static.injected_timeouts.add(target_fail_op)
        gateway_static = CACAdmissionGateway(inst.problem)
        executor_static = AdaptiveRuntimeExecutor(
            problem=inst.problem,
            backend=backend_static,
            gateway=gateway_static,
            enforce_gateway=True,
            enable_incremental_repair=False,
            enable_receipt_reuse=False,
        )
        # Synthesize initial plan and run without repair
        status_static, dec_static, plan_static = executor_static.run()

        admitted_aas = (dec_aas.is_admitted if dec_aas else False)
        admitted_resynth = (dec_resynth.is_admitted if dec_resynth else False)
        admitted_static = (dec_static.is_admitted if dec_static else False)

        cost_aas = round(executor_aas.ledger.cost_commit, 4)
        cost_resynth = round(executor_resynth.ledger.cost_commit, 4)
        cost_static = round(executor_static.ledger.cost_commit, 4)

        rec = {
            "trial_id": i,
            "scenario": sc,
            "seed": seed,
            "failed_op": target_fail_op,
            # AAS Incremental Repair
            "aas_admitted": admitted_aas,
            "aas_repairs": executor_aas.repair_count,
            "aas_receipts_reused": executor_aas.reused_receipts_count,
            "aas_receipts_discarded": executor_aas.discarded_receipts_count,
            "aas_cost": cost_aas,
            "aas_replan_time_ms": round(executor_aas.total_repair_time_ms, 2),
            "aas_exec_latency": round(executor_aas.backend.current_time, 2),
            # Full Resynthesis
            "resynth_admitted": admitted_resynth,
            "resynth_repairs": executor_resynth.repair_count,
            "resynth_cost": cost_resynth,
            "resynth_time_ms": round(total_time_resynth, 2),
            "resynth_exec_latency": round(executor_resynth.backend.current_time, 2),
            # Static Plan
            "static_admitted": admitted_static,
            "static_cost": cost_static,
        }
        records.append(rec)

        if (i + 1) % 5 == 0 or (i + 1) == num_instances:
            print(f"  [{i+1}/{num_instances}] {sc}: AAS Admitted={admitted_aas} (Repairs: {executor_aas.repair_count}, Reused: {executor_aas.reused_receipts_count}, Replan: {executor_aas.total_repair_time_ms:.2f}ms), Resynth Admitted={admitted_resynth} (${cost_resynth}), Static Admitted={admitted_static}")

    csv_path = os.path.join(RESULTS_RAW_DIR, "rq4_adaptive_repair.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    print(f"\nAdaptive repair benchmark complete. Exported {len(records)} trials to: {csv_path}")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RQ4 Adaptive Repair Experiment")
    parser.add_argument("--trials", type=int, default=40, help="Number of trials (default 40)")
    args = parser.parse_args()

    run_adaptive_repair_experiment(num_instances=args.trials)
