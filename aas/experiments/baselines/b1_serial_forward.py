"""Baseline 1: Serial Forward / ASAP Scheduler.

Executes evidence acquisition sequentially in declared order with immediate dispatch.
"""
from __future__ import annotations
import time
from aas.model import ASPProblem, Plan, SolutionStatus


def schedule_b1_serial_forward(problem: ASPProblem) -> Plan:
    start_cpu = time.perf_counter()
    tc = problem.temporal

    # 1. Select operations sequentially to fulfill quorums
    selected_ops: list[str] = []
    witness_assignments: dict[str, frozenset[str]] = {}

    for obl_id, obl in problem.obligations.items():
        needed = obl.quorum_cardinality
        assigned = []
        for op_id, op in sorted(problem.operations.items(), key=lambda kv: kv[1].cost):
            if problem.check_eligibility(op_id, obl_id):
                if op_id not in assigned:
                    assigned.append(op_id)
                if op_id not in selected_ops:
                    # Include prerequisites first if any
                    for pre in sorted(list(op.prerequisites)):
                        if pre not in selected_ops:
                            selected_ops.append(pre)
                    selected_ops.append(op_id)
                if len(assigned) >= needed:
                    break
        witness_assignments[obl_id] = frozenset(assigned)

    # 2. Schedule serially starting from t0
    current_t = tc.t0
    start_times: dict[str, float] = {}
    completion_times: dict[str, float] = {}

    for op_id in selected_ops:
        op = problem.operations[op_id]
        # Must start after prerequisites
        for pre in op.prerequisites:
            if pre in completion_times:
                current_t = max(current_t, completion_times[pre])
        start_times[op_id] = round(current_t, 4)
        c_time = current_t + op.conservative_latency
        completion_times[op_id] = round(c_time, 4)
        current_t = c_time

    # Dispatch time is immediate once all complete + delta_ready
    dispatch_time = round(current_t + tc.delta_ready, 4)
    total_cost = sum(problem.operations[op_id].cost for op_id in selected_ops)
    total_latency = dispatch_time - tc.t0

    cpu_ms = (time.perf_counter() - start_cpu) * 1000.0

    return Plan(
        status=SolutionStatus.FEASIBLE_NOT_PROVEN_OPTIMAL,
        selected_operations=frozenset(selected_ops),
        witness_assignments=witness_assignments,
        start_times=start_times,
        completion_times=completion_times,
        dispatch_time=dispatch_time,
        total_cost=total_cost,
        total_latency=total_latency,
        optimality_gap=None,
        cpu_time_ms=cpu_ms,
    )
