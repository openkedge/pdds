"""Baseline 6: Constraint-Aware Selection + Separate Scheduling (No Benders Conflict Cuts).

Solves Master ILP once to select the minimum-cost EFD-compliant portfolio.
Then attempts temporal scheduling on that portfolio. If temporal scheduling fails,
it aborts immediately without conflict-driven refinement.
"""
from __future__ import annotations
import time
from aas.model import ASPProblem, Plan, SolutionStatus
from aas.optimization.master_ilp import MasterILPSolver
from aas.temporal.backward_jit import solve_backward_jit
from aas.temporal.authoritative_solver import solve_authoritative_temporal


def schedule_b6_separate_sched(problem: ASPProblem) -> Plan:
    start_cpu = time.perf_counter()
    tc = problem.temporal

    # 1. Single Master ILP solve
    master = MasterILPSolver(problem)
    sol = master.solve()

    if sol.status != SolutionStatus.OPTIMAL or not sol.candidate:
        cpu_ms = (time.perf_counter() - start_cpu) * 1000.0
        return Plan(
            status=SolutionStatus.INFEASIBLE_PROVEN,
            selected_operations=frozenset(),
            witness_assignments={},
            start_times={},
            completion_times={},
            dispatch_time=tc.t_dead,
            total_cost=0.0,
            total_latency=0.0,
            cpu_time_ms=cpu_ms,
        )

    # 2. Try temporal scheduling WITHOUT conflict feedback loop
    k_max = problem.budgets.k_max
    if k_max is None:
        t_res = solve_backward_jit(
            problem=problem,
            selected_operations=sol.candidate.selected_operations,
            witness_assignments=sol.candidate.witness_assignments,
        )
    else:
        t_res = solve_authoritative_temporal(problem,
            selected_operations=sol.candidate.selected_operations,
            witness_assignments=sol.candidate.witness_assignments,
        )

    cpu_ms = (time.perf_counter() - start_cpu) * 1000.0

    if not t_res.is_feasible:
        # Separate scheduling does NOT refine master ILP!
        return Plan(
            status=SolutionStatus.INFEASIBLE_PROVEN,
            selected_operations=sol.candidate.selected_operations,
            witness_assignments=sol.candidate.witness_assignments,
            start_times={},
            completion_times={},
            dispatch_time=tc.t_dead,
            total_cost=sol.candidate.cost,
            total_latency=0.0,
            cpu_time_ms=cpu_ms,
        )

    return Plan(
        status=SolutionStatus.OPTIMAL,
        selected_operations=sol.candidate.selected_operations,
        witness_assignments=sol.candidate.witness_assignments,
        start_times=t_res.start_times,
        completion_times={u: t_res.start_times[u] + problem.operations[u].conservative_latency for u in t_res.start_times},
        dispatch_time=t_res.dispatch_time,
        total_cost=sol.candidate.cost,
        total_latency=t_res.dispatch_time - tc.t0,
        optimality_gap=None,
        cpu_time_ms=cpu_ms,
    )
