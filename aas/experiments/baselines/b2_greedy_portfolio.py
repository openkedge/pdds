"""Baseline 2: Greedy Cost Portfolio Scheduler.

Selects the cheapest set of verifiers covering required obligations without
EFD-aware diversity optimization, and schedules them ASAP in parallel.
"""
from __future__ import annotations
import time
from aas.model import ASPProblem, Plan, SolutionStatus


def schedule_b2_greedy_portfolio(problem: ASPProblem) -> Plan:
    start_cpu = time.perf_counter()
    tc = problem.temporal
    k_max = problem.budgets.k_max or 9999

    # 1. Greedy selection: cheapest eligible operations for each obligation
    selected_ops_set: set[str] = set()
    witness_assignments: dict[str, set[str]] = {obl_id: set() for obl_id in problem.obligations}

    for obl_id, obl in problem.obligations.items():
        # Sort eligible operations by cost ascending
        eligible = [
            (op_id, op) for op_id, op in problem.operations.items()
            if problem.check_eligibility(op_id, obl_id)
        ]
        eligible.sort(key=lambda item: item[1].cost)

        for op_id, op in eligible:
            witness_assignments[obl_id].add(op_id)
            selected_ops_set.add(op_id)
            # Add prerequisites
            for pre in op.prerequisites:
                selected_ops_set.add(pre)
            if len(witness_assignments[obl_id]) >= obl.quorum_cardinality:
                break

    # 2. Schedule ASAP forward respecting prerequisites and k_max concurrency
    # Topological sort of selected ops
    ready_ops = sorted(list(selected_ops_set))
    start_times: dict[str, float] = {}
    completion_times: dict[str, float] = {}

    # Event-driven forward ASAP scheduling
    unassigned = set(ready_ops)
    in_flight: dict[str, float] = {}  # op_id -> completion_time
    current_time = tc.t0

    while unassigned or in_flight:
        # Check completed
        completed = [op for op, c_t in in_flight.items() if c_t <= current_time + 1e-9]
        for op in completed:
            completion_times[op] = round(in_flight.pop(op), 4)

        # Launch ready operations up to k_max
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

        # Advance to next event
        if in_flight:
            next_t = min(in_flight.values())
            current_time = max(current_time, next_t)
        elif unassigned:
            # Should not happen unless deadlock in prerequisites
            current_time += 0.1

    max_c = max(completion_times.values(), default=tc.t0)
    dispatch_time = round(max_c + tc.delta_ready, 4)
    total_cost = sum(problem.operations[op].cost for op in selected_ops_set)
    total_latency = dispatch_time - tc.t0

    cpu_ms = (time.perf_counter() - start_cpu) * 1000.0

    return Plan(
        status=SolutionStatus.FEASIBLE_NOT_PROVEN_OPTIMAL,
        selected_operations=frozenset(selected_ops_set),
        witness_assignments={k: frozenset(v) for k, v in witness_assignments.items()},
        start_times=start_times,
        completion_times=completion_times,
        dispatch_time=dispatch_time,
        total_cost=total_cost,
        total_latency=total_latency,
        optimality_gap=None,
        cpu_time_ms=cpu_ms,
    )
