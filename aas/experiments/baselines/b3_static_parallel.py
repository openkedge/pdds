"""Baseline 3: Static Parallel Scheduler.

Selects operations satisfying EFD cuts via Master ILP, but dispatches all operations
concurrently ASAP at t=0 without backward JIT alignment.
"""
from __future__ import annotations
import time
from aas.model import ASPProblem, Plan, SolutionStatus
from aas.optimization.master_ilp import MasterILPSolver


def schedule_b3_static_parallel(problem: ASPProblem) -> Plan:
    start_cpu = time.perf_counter()
    tc = problem.temporal
    k_max = problem.budgets.k_max or 9999

    # 1. Solve Master ILP to obtain EFD-compliant optimal witness selection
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

    selected_ops_set = set(sol.candidate.selected_operations)
    # Add prerequisites
    for op in list(selected_ops_set):
        for pre in problem.operations[op].prerequisites:
            selected_ops_set.add(pre)

    # 2. Schedule ASAP forward from t0
    unassigned = set(selected_ops_set)
    in_flight: dict[str, float] = {}
    start_times: dict[str, float] = {}
    completion_times: dict[str, float] = {}
    current_time = tc.t0

    while unassigned or in_flight:
        completed = [op for op, c_t in in_flight.items() if c_t <= current_time + 1e-9]
        for op in completed:
            completion_times[op] = round(in_flight.pop(op), 4)

        available_slots = k_max - len(in_flight)
        candidates = [
            op for op in sorted(list(unassigned))
            if all(pre in completion_times for pre in problem.operations[op].prerequisites)
        ]

        to_launch = candidates[:available_slots]
        for op in to_launch:
            unassigned.remove(op)
            s_t = round(current_time, 4)
            c_t = s_t + problem.operations[op].conservative_latency
            start_times[op] = s_t
            in_flight[op] = c_t

        if not unassigned and not in_flight:
            break

        if in_flight:
            next_t = min(in_flight.values())
            current_time = max(current_time, next_t)
        elif unassigned:
            current_time += 0.1

    max_c = max(completion_times.values(), default=tc.t0)
    dispatch_time = round(max_c + tc.delta_ready, 4)
    total_cost = sum(problem.operations[op].cost for op in selected_ops_set)
    total_latency = dispatch_time - tc.t0

    cpu_ms = (time.perf_counter() - start_cpu) * 1000.0

    return Plan(
        status=SolutionStatus.OPTIMAL if (sol.status == SolutionStatus.OPTIMAL and sol.candidate) else SolutionStatus.INFEASIBLE_PROVEN,
        selected_operations=frozenset(selected_ops_set),
        witness_assignments=sol.candidate.witness_assignments,
        start_times=start_times,
        completion_times=completion_times,
        dispatch_time=dispatch_time,
        total_cost=total_cost,
        total_latency=total_latency,
        optimality_gap=None,
        cpu_time_ms=cpu_ms,
    )
