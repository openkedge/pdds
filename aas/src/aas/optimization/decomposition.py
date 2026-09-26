"""Logic-Based Benders Decomposition (LBBD) for AAS."""
from __future__ import annotations
import time
from typing import Any
from aas.model import ASPProblem, Plan, SolutionStatus
from aas.optimization.master_ilp import MasterILPSolver
from aas.temporal.authoritative_solver import solve_authoritative_temporal
from aas.temporal.backward_jit import compute_critical_path
from aas.model.validator import validate_prospective_plan


def solve_decomposed_aas(
    problem: ASPProblem,
    max_iterations: int = 100,
    time_limit_sec: float | None = None,
) -> Plan:
    """Execute the sound LBBD master-subproblem loop."""
    problem.validate_well_formedness()
    start_time = time.perf_counter()

    master_solver = MasterILPSolver(problem)
    assignment_cuts: list[frozenset[tuple[str, str]]] = []
    structural_cuts: list[frozenset[str]] = []
    conflict_trace: list[dict[str, Any]] = []

    iteration = 0
    while iteration < max_iterations:
        iteration += 1

        elapsed = time.perf_counter() - start_time
        remaining_time = (time_limit_sec - elapsed) if time_limit_sec else None
        if remaining_time is not None and remaining_time <= 0:
            return Plan(
                status=SolutionStatus.TIMEOUT_NO_INCUMBENT,
                conflict_trace=conflict_trace,
                metadata={"iterations": iteration, "reason": "Time limit expired"},
            )

        # 1. Solve Master ILP
        master_res = master_solver.solve(
            assignment_cuts=assignment_cuts,
            structural_cuts=structural_cuts,
            time_limit_sec=remaining_time,
        )

        if master_res.status == SolutionStatus.UNSUPPORTED:
            return Plan(
                status=SolutionStatus.UNSUPPORTED,
                conflict_trace=conflict_trace,
                metadata={"reason": master_res.explanation},
            )

        if master_res.status == SolutionStatus.INFEASIBLE_PROVEN:
            return Plan(
                status=SolutionStatus.INFEASIBLE_PROVEN,
                conflict_trace=conflict_trace,
                metadata={"iterations": iteration, "explanation": "Master ILP proven infeasible."},
            )

        if master_res.status != SolutionStatus.OPTIMAL or not master_res.candidate:
            return Plan(
                status=master_res.status,
                conflict_trace=conflict_trace,
                metadata={"iterations": iteration, "explanation": master_res.explanation},
            )

        cand = master_res.candidate

        # 2. Subproblem: Authoritative Temporal Feasibility
        temporal_res = solve_authoritative_temporal(
            problem=problem,
            selected_operations=cand.selected_operations,
            witness_assignments=cand.witness_assignments,
        )

        # 3. If temporally feasible, construct plan and validate
        if temporal_res.is_feasible:
            completion_times = {
                op_id: temporal_res.start_times[op_id] + problem.operations[op_id].conservative_latency
                for op_id in cand.selected_operations
            }
            plan = Plan(
                status=SolutionStatus.OPTIMAL,
                selected_operations=cand.selected_operations,
                transitive_prerequisites=cand.transitive_prerequisites,
                witness_assignments=cand.witness_assignments,
                non_witness_operations=cand.non_witness_operations,
                start_times=temporal_res.start_times,
                completion_times=completion_times,
                dispatch_time=temporal_res.dispatch_time,
                total_cost=cand.cost,
                total_tokens=cand.tokens,
                total_risk=cand.risk,
                total_latency=temporal_res.dispatch_time - problem.temporal.t0,
                conflict_trace=conflict_trace,
                metadata={
                    "iterations": iteration,
                    "decomposition_runtime_ms": (time.perf_counter() - start_time) * 1000.0,
                },
            )
            # Prospective validation guard
            val_res = validate_prospective_plan(problem, plan)
            if val_res.is_admissible:
                return plan
            # If validation failed unexpectedly, record violation and fallthrough to conflict cut
            temporal_res.failure_reason = f"Plan validation failure: {val_res.violations}"

        # 4. Generate only conflicts that are independently certified.
        tc = problem.temporal
        # Check if critical path of selected operations exceeds deadline
        cp = compute_critical_path(cand.selected_operations, problem.operations, tc.epsilon_guard)
        if tc.t0 + cp + tc.delta_ready > tc.t_dead - tc.delta_exec + 1e-9:
            # Structural cut on the operations
            s_cut = frozenset(cand.selected_operations)
            structural_cuts.append(s_cut)
            conflict_trace.append({
                "iteration": iteration,
                "cut_type": "STRUCTURAL_PRECEDENCE",
                "violated_operations": sorted(list(s_cut)),
                "reason": temporal_res.failure_reason,
            })
        else:
            # Under this model receipts are observed at operation start. A
            # witness whose lifetime is shorter than its own bounded execution
            # plus the protected dispatch window cannot ever be assigned.
            impossible_pairs = []
            for obl_id, witnesses in cand.witness_assignments.items():
                for wid in witnesses:
                    op = problem.operations[wid]
                    obl = problem.obligations[obl_id]
                    lifespan = min(op.evidence_lifetime, obl.freshness_lifetime)
                    required = (
                        op.conservative_latency + tc.delta_ready
                        + tc.delta_exec + tc.epsilon_skew
                    )
                    if lifespan + 1e-9 < required:
                        impossible_pairs.append((wid, obl_id))

            if impossible_pairs:
                for pair in sorted(impossible_pairs):
                    assignment_cuts.append(frozenset([pair]))
                conflict_trace.append({
                    "iteration": iteration,
                    "cut_type": "CERTIFIED_WITNESS_LIFETIME",
                    "violated_pairs": [f"{w}->{obl}" for w, obl in sorted(impossible_pairs)],
                    "reason": temporal_res.failure_reason,
                })
            else:
                return Plan(
                    status=SolutionStatus.INDETERMINATE,
                    conflict_trace=conflict_trace,
                    metadata={
                        "iterations": iteration,
                        "reason": "Temporal search found no schedule but produced no infeasibility certificate.",
                        "selected_operations": sorted(cand.selected_operations),
                    },
                )

    return Plan(
        status=SolutionStatus.TIMEOUT_NO_INCUMBENT,
        conflict_trace=conflict_trace,
        metadata={"iterations": iteration, "reason": "Max decomposition iterations reached"},
    )
