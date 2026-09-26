"""Authoritative Temporal Feasibility Solver.

Can find alternative serializations and placements when Backward JIT produces
avoidable concurrency collisions (such as K_max bounds or serialization).
"""
from __future__ import annotations
import itertools
from typing import Mapping
from aas.model import ASPProblem
from aas.temporal.backward_jit import (
    TemporalScheduleResult,
    solve_backward_jit,
    compute_critical_path,
)


def solve_authoritative_temporal(
    problem: ASPProblem,
    selected_operations: frozenset[str],
    witness_assignments: Mapping[str, frozenset[str]],
    exact_fallback_max_ops: int = 6,
) -> TemporalScheduleResult:
    """Find a valid temporal schedule, with bounded exhaustive fallback.

    1. Try fast backward-JIT first.
    2. If backward-JIT fails, explore slack-aware scheduling under K_max.
    3. For small portfolios, search all bounded concurrency track orderings.

    A failed heuristic search is not an infeasibility certificate.
    """
    # Fast path: try backward JIT
    fast_res = solve_backward_jit(problem, selected_operations, witness_assignments)
    if fast_res.is_feasible:
        return fast_res

    tc = problem.temporal
    k_max = problem.budgets.k_max
    v_set = selected_operations
    v_list = sorted(list(v_set))
    ops = problem.operations

    t_cp = compute_critical_path(v_set, ops, tc.epsilon_guard)
    t_min = tc.t0 + t_cp + tc.delta_ready
    t_max = tc.t_dead - tc.delta_exec

    # If critical path itself exceeds deadline, provably infeasible
    if t_min > t_max + 1e-9:
        return TemporalScheduleResult(
            is_feasible=False,
            failure_reason="Critical path exceeds deadline: structural precedence violation.",
            critical_path_latency=t_cp,
        )

    # General K_max bounded slack-aware scheduling
    eff_k_max = k_max if k_max is not None else len(v_set)
    grid_step = max(tc.grid_step, 0.05)
    num_steps = max(1, int(round((t_max - t_min) / grid_step)))

    for step in range(num_steps + 1):
        t_target = t_min + step * grid_step
        if t_target > t_max + 1e-9:
            break

        # Compute allowable start time intervals [earliest_allowed, latest_allowed]
        earliest_allowed: dict[str, float] = {}
        latest_allowed: dict[str, float] = {}

        for u in v_set:
            min_life = float("inf")
            for obl_id, w_set in witness_assignments.items():
                if u in w_set:
                    obl = problem.obligations[obl_id]
                    eff = min(obl.freshness_lifetime, ops[u].evidence_lifetime)
                    if eff < min_life:
                        min_life = eff

            if min_life < float("inf"):
                # Must not start before this or receipt will be stale at dispatch + delta_exec
                earliest_allowed[u] = max(tc.t0, t_target + tc.delta_exec + tc.epsilon_skew - min_life)
            else:
                earliest_allowed[u] = tc.t0

            latest_allowed[u] = t_target - tc.delta_ready - ops[u].conservative_latency - tc.epsilon_guard

        # Event-driven forward simulation respecting K_max and priorities
        unassigned = set(v_set)
        in_flight: dict[str, float] = {}
        st: dict[str, float] = {}
        comp: dict[str, float] = {}
        curr_t = tc.t0
        valid = True

        while unassigned or in_flight:
            done = [op for op, ct in in_flight.items() if ct <= curr_t + 1e-9]
            for op in done:
                comp[op] = in_flight.pop(op)

            # Ready operations: prerequisites satisfied and time reached release
            ready = [
                op for op in unassigned
                if curr_t >= earliest_allowed[op] - 1e-9
                and all(pre in comp for pre in ops[op].prerequisites)
            ]

            # Priority to operations with least slack (latest_allowed)
            ready.sort(key=lambda op: latest_allowed[op])
            available_slots = eff_k_max - len(in_flight)

            for op in ready[:available_slots]:
                unassigned.remove(op)
                st[op] = round(curr_t, 4)
                in_flight[op] = round(curr_t + ops[op].conservative_latency, 4)

            if not unassigned and not in_flight:
                break

            future_times = [ct for ct in in_flight.values() if ct > curr_t + 1e-9]
            future_releases = [earliest_allowed[op] for op in unassigned if earliest_allowed[op] > curr_t + 1e-9]
            all_next = future_times + future_releases

            if all_next:
                curr_t = min(all_next)
            else:
                valid = False
                break

        if valid and len(st) == len(v_set):
            # Check whether all operations finished in time
            if max(comp.values(), default=0.0) + tc.delta_ready <= t_target + 1e-9:
                # Validate freshness of all witness receipts
                all_fresh = True
                for u in v_set:
                    for obl_id, w_set in witness_assignments.items():
                        if u in w_set:
                            obl = problem.obligations[obl_id]
                            eff_life = min(obl.freshness_lifetime, ops[u].evidence_lifetime)
                            exp_time = st[u] + eff_life - tc.epsilon_skew
                            if t_target + tc.delta_exec > exp_time + 1e-9:
                                all_fresh = False
                                break
                    if not all_fresh:
                        break

                if all_fresh:
                    return TemporalScheduleResult(
                        is_feasible=True,
                        start_times=st,
                        dispatch_time=t_target,
                        critical_path_latency=t_cp,
                    )

    if len(v_set) <= exact_fallback_max_ops:
        # The independent oracle's temporal search enumerates track orderings.
        # Its positive result is validated by the caller; a negative result is
        # still treated as an uncertified failure, since dispatch placement uses
        # a finite grid.
        from aas.optimization.exact_oracle import ExactOracle

        found, schedule = ExactOracle(problem)._solve_temporal_stn(
            v_set, dict(witness_assignments)
        )
        if found and schedule is not None:
            start_times, dispatch_time = schedule
            return TemporalScheduleResult(
                is_feasible=True,
                start_times=start_times,
                dispatch_time=dispatch_time,
                critical_path_latency=t_cp,
            )

    return TemporalScheduleResult(
        is_feasible=False,
        failure_reason="No schedule found by bounded temporal search; infeasibility is unproven.",
        critical_path_latency=t_cp,
    )
