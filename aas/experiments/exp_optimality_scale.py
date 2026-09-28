"""RQ3 & RQ6 Experiment: Joint Optimality Gap and Solver Scalability."""
from __future__ import annotations
import argparse
import os
import time
import csv
import json
from aas.model import (
    ASPProblem,
    Obligation,
    AssuranceOperation,
    ResourceBudgets,
    TemporalConstraints,
    SolutionStatus,
)
from aas.optimization.decomposition import solve_decomposed_aas
from aas.optimization.exact_oracle import solve_exact_oracle
from experiments.scenarios.benchmark import generate_benchmark_instance
from experiments.scenarios.common import FAULT_DOMAINS
from experiments.runner import RESULTS_RAW_DIR


def run_optimality_comparison(
    num_instances: int = 30,
    base_seed: int = 4000,
) -> list[dict]:
    """Compare Decomposed AAS with the Exact Joint Oracle on bounded instances."""
    print(f"============================================================")
    print(f"RQ3: OPTIMALITY GAP BENCHMARK (AAS vs Exact Oracle, {num_instances} instances)")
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
            kappa_E_target=2,
            inject_faults=False,
        )

        # 1. Exact Joint Oracle
        t0_oracle = time.perf_counter()
        plan_oracle = solve_exact_oracle(inst.problem)
        oracle_time_ms = (time.perf_counter() - t0_oracle) * 1000.0

        # 2. Decomposed AAS
        t0_aas = time.perf_counter()
        plan_aas = solve_decomposed_aas(inst.problem)
        aas_time_ms = (time.perf_counter() - t0_aas) * 1000.0

        # Compute metrics
        both_feasible = plan_oracle.is_feasible and plan_aas.is_feasible
        feasibility_agreement = (plan_oracle.is_feasible == plan_aas.is_feasible)

        opt_gap_pct = 0.0
        if both_feasible and plan_oracle.total_cost > 0:
            opt_gap_pct = round(((plan_aas.total_cost - plan_oracle.total_cost) / plan_oracle.total_cost) * 100.0, 4)

        rec = {
            "instance_id": inst.scenario_id,
            "scenario": sc,
            "seed": seed,
            "oracle_status": plan_oracle.status.value,
            "aas_status": plan_aas.status.value,
            "feasibility_agreement": feasibility_agreement,
            "oracle_cost": plan_oracle.total_cost if plan_oracle.is_feasible else None,
            "aas_cost": plan_aas.total_cost if plan_aas.is_feasible else None,
            "optimality_gap_pct": opt_gap_pct if both_feasible else None,
            "oracle_latency_sec": plan_oracle.total_latency if plan_oracle.is_feasible else None,
            "aas_latency_sec": plan_aas.total_latency if plan_aas.is_feasible else None,
            "oracle_time_ms": round(oracle_time_ms, 2),
            "aas_time_ms": round(aas_time_ms, 2),
            "aas_cuts_count": len(plan_aas.conflict_trace),
        }
        records.append(rec)
        if (i + 1) % 5 == 0 or (i + 1) == num_instances:
            print(f"  [{i+1}/{num_instances}] {inst.scenario_id}: Oracle Cost ${rec['oracle_cost']}, AAS Cost ${rec['aas_cost']}, Gap: {rec['optimality_gap_pct']}%, AAS CPU: {rec['aas_time_ms']}ms vs Oracle: {rec['oracle_time_ms']}ms")

    return records


def run_scalability_sweep(
    base_seed: int = 4500,
) -> list[dict]:
    """Sweep problem size (obligations and operations) to measure solver scaling."""
    print(f"\n============================================================")
    print(f"RQ6: SOLVER SCALABILITY SWEEP (Varying obligations and operations)")
    print(f"============================================================")

    scale_configs = [
        {"num_obls": 2, "ops_per_obl": 2},
        {"num_obls": 4, "ops_per_obl": 2},
        {"num_obls": 6, "ops_per_obl": 2},
        {"num_obls": 8, "ops_per_obl": 2},
        {"num_obls": 10, "ops_per_obl": 2},
        {"num_obls": 12, "ops_per_obl": 3},
        {"num_obls": 16, "ops_per_obl": 3},
    ]

    records: list[dict] = []
    domain_list = sorted(list(FAULT_DOMAINS))

    for cfg in scale_configs:
        n_obls = cfg["num_obls"]
        ops_per_obl = cfg["ops_per_obl"]
        total_ops = n_obls * ops_per_obl

        times: list[float] = []
        cuts_list: list[int] = []

        # Run 5 repetitions per configuration
        for rep in range(5):
            obls: dict[str, Obligation] = {}
            ops: dict[str, AssuranceOperation] = {}
            for o_idx in range(n_obls):
                obl_id = f"obl_{o_idx}"
                ev_class = f"ev_{o_idx}"
                obls[obl_id] = Obligation(
                    id=obl_id,
                    predicate=f"p_{o_idx} == true",
                    accepted_evidence_classes=frozenset([ev_class]),
                    quorum_cardinality=2,
                    efd_threshold=2,
                    freshness_lifetime=15.0,
                )
                for a_idx in range(ops_per_obl):
                    op_id = f"op_{o_idx}_{a_idx}"
                    # Assign fault domains to ensure diversity is possible
                    fd1 = domain_list[(o_idx * 3 + a_idx) % len(domain_list)]
                    ops[op_id] = AssuranceOperation(
                        id=op_id,
                        cost=0.01 * (a_idx + 1),
                        nominal_latency=0.5 + 0.2 * a_idx,
                        conservative_latency=0.7 + 0.2 * a_idx,
                        evidence_lifetime=15.0,
                        exposure_set=frozenset([fd1]),
                        coverage=frozenset([(obl_id, ev_class)]),
                    )

            tc = TemporalConstraints(t0=0.0, t_dead=30.0, delta_verify=0.1, delta_mint=0.05, delta_disp=0.05, delta_exec=0.5)
            prob = ASPProblem(obligations=obls, operations=ops, fault_domains=FAULT_DOMAINS, temporal=tc)

            t0 = time.perf_counter()
            plan = solve_decomposed_aas(prob)
            assert plan.is_feasible, f"Scaling fixture unexpectedly infeasible: {plan.status.value}"
            ms = (time.perf_counter() - t0) * 1000.0
            times.append(ms)
            cuts_list.append(len(plan.conflict_trace))

        mean_ms = round(sum(times) / len(times), 2)
        p95_ms = round(sorted(times)[int(0.95 * len(times))], 2)
        mean_cuts = round(sum(cuts_list) / len(cuts_list), 1)

        rec = {
            "num_obligations": n_obls,
            "num_operations": total_ops,
            "feasible_repetitions": len(times),
            "mean_solver_time_ms": mean_ms,
            "p95_solver_time_ms": p95_ms,
            "mean_cuts": mean_cuts,
        }
        records.append(rec)
        print(f"  Obls: {n_obls:2d}, Total Ops: {total_ops:2d} -> Mean Solve: {mean_ms:6.2f}ms (p95: {p95_ms:6.2f}ms), Cuts: {mean_cuts}")

    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RQ3 & RQ6 Optimality and Scaling")
    parser.add_argument("--instances", type=int, default=30, help="Instances for optimality check (default 30)")
    args = parser.parse_args()

    # 1. Optimality
    opt_records = run_optimality_comparison(num_instances=args.instances)
    csv_opt = os.path.join(RESULTS_RAW_DIR, "rq3_optimality_gap.csv")
    with open(csv_opt, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(opt_records[0].keys()))
        writer.writeheader()
        writer.writerows(opt_records)

    # 2. Scalability
    scale_records = run_scalability_sweep()
    csv_scale = os.path.join(RESULTS_RAW_DIR, "rq6_scalability.csv")
    with open(csv_scale, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(scale_records[0].keys()))
        writer.writeheader()
        writer.writerows(scale_records)

    print(f"\nExported optimality and scaling results to: {csv_opt} and {csv_scale}")
