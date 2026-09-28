"""Progress-Based Greedy Fallback Heuristic (Section 5.6, Eq. 180)."""
from __future__ import annotations
import time
from typing import Mapping
from aas.model import ASPProblem, Plan, SolutionStatus
from aas.epistemic.diversity import calculate_kappa_e
from aas.temporal.authoritative_solver import solve_authoritative_temporal
from aas.model.validator import validate_prospective_plan


def solve_greedy_heuristic(
    problem: ASPProblem,
    lambda_kappa: float = 3.0,
    epsilon_cost: float = 1e-4,
) -> Plan:
    """Execute progress-based marginal score greedy selection."""
    problem.validate_well_formedness()
    start_t = time.perf_counter()

    exposure_map = {op_id: problem.get_exposure_set(op_id) for op_id in problem.operations}
    v_selected: set[str] = set()
    witness_assignments: dict[str, set[str]] = {obl_id: set() for obl_id in problem.obligations}

    # Helper to calculate kappa_E for an obligation
    def get_curr_kappa(obl_id: str) -> float:
        w_set = witness_assignments[obl_id]
        if not w_set:
            return 0.0
        exps = [exposure_map[w] for w in w_set]
        partial_m = min(len(exps), problem.obligations[obl_id].quorum_cardinality)
        k, _ = calculate_kappa_e(exps, problem.fault_domains, partial_m)
        return k

    # Check if satisfied
    def is_all_satisfied() -> bool:
        for obl_id, obl in problem.obligations.items():
            if len(witness_assignments[obl_id]) < obl.quorum_cardinality:
                return False
            if get_curr_kappa(obl_id) < obl.efd_threshold:
                return False
        return True

    # Main greedy loop
    max_steps = len(problem.operations) * len(problem.obligations)
    for _ in range(max_steps):
        if is_all_satisfied():
            break

        best_op: str | None = None
        best_score = -float("inf")

        for op_id, op in problem.operations.items():
            # Marginal cost
            # If op or prerequisites not yet selected, account for their marginal costs
            needed_ops = problem.get_prerequisite_closure([op_id])
            unselected = needed_ops - v_selected
            marginal_cost = sum(problem.operations[u].cost for u in unselected)

            # Check budgets with unselected
            if sum(problem.operations[u].cost for u in v_selected.union(unselected)) > problem.budgets.cost_budget:
                continue

            # Calculate progress across obligations
            delta_q_total = 0
            delta_k_total = 0.0

            for obl_id, obl in problem.obligations.items():
                if not problem.check_eligibility(op_id, obl_id):
                    continue
                if op_id in witness_assignments[obl_id]:
                    continue

                curr_q = len(witness_assignments[obl_id])
                if curr_q < obl.quorum_cardinality:
                    delta_q_total += 1

                curr_k = get_curr_kappa(obl_id)
                new_w = list(witness_assignments[obl_id]) + [op_id]
                new_exps = [exposure_map[w] for w in new_w]
                partial_m = min(len(new_exps), obl.quorum_cardinality)
                new_k, _ = calculate_kappa_e(new_exps, problem.fault_domains, partial_m)
                prog_k = max(0.0, min(new_k, float(obl.efd_threshold)) - curr_k)
                delta_k_total += prog_k

            total_progress = delta_q_total + (lambda_kappa * delta_k_total)
            if total_progress <= 0:
                continue

            # Temporal feasibility guard
            test_selected = v_selected.union(needed_ops)
            test_assignments = {obl: frozenset(w) for obl, w in witness_assignments.items()}
            # Assign op_id to eligible obligations
            for obl_id in problem.obligations:
                if problem.check_eligibility(op_id, obl_id):
                    test_assignments[obl_id] = test_assignments[obl_id].union([op_id])

            t_res = solve_authoritative_temporal(problem, frozenset(test_selected), test_assignments)
            if not t_res.is_feasible:
                continue

            score = total_progress / (marginal_cost + epsilon_cost)
            if score > best_score:
                best_score = score
                best_op = op_id

        if best_op is None:
            # Greedy could not make further progress
            break

        # Commit best_op
        closure = problem.get_prerequisite_closure([best_op])
        v_selected.update(closure)
        for obl_id, obl in problem.obligations.items():
            if problem.check_eligibility(best_op, obl_id):
                # Only add if quorum or diversity needed
                if len(witness_assignments[obl_id]) < obl.quorum_cardinality or get_curr_kappa(obl_id) < obl.efd_threshold:
                    witness_assignments[obl_id].add(best_op)

    if not is_all_satisfied():
        return Plan(
            status=SolutionStatus.TIMEOUT_NO_INCUMBENT,
            metadata={"explanation": "Greedy heuristic terminated without satisfying all quorums or EFD thresholds."},
        )

    # Final schedule
    frozen_assignments = {obl: frozenset(w) for obl, w in witness_assignments.items()}
    final_t_res = solve_authoritative_temporal(problem, frozenset(v_selected), frozen_assignments)
    if not final_t_res.is_feasible:
        return Plan(
            status=SolutionStatus.TIMEOUT_NO_INCUMBENT,
            metadata={"explanation": "Greedy final plan failed temporal scheduling."},
        )

    completion_times = {
        op_id: final_t_res.start_times[op_id] + problem.operations[op_id].conservative_latency
        for op_id in v_selected
    }
    tot_cost = sum(problem.operations[op].cost for op in v_selected)
    tot_tokens = sum(problem.operations[op].tokens for op in v_selected)
    tot_risk = sum(problem.operations[op].risk for op in v_selected)

    plan = Plan(
        status=SolutionStatus.FEASIBLE_NOT_PROVEN_OPTIMAL,
        selected_operations=frozenset(v_selected),
        transitive_prerequisites=frozenset(v_selected - set.union(*witness_assignments.values())),
        witness_assignments=frozen_assignments,
        non_witness_operations=frozenset(v_selected - set.union(*witness_assignments.values())),
        start_times=final_t_res.start_times,
        completion_times=completion_times,
        dispatch_time=final_t_res.dispatch_time,
        total_cost=tot_cost,
        total_tokens=tot_tokens,
        total_risk=tot_risk,
        total_latency=final_t_res.dispatch_time - problem.temporal.t0,
        metadata={"elapsed_ms": (time.perf_counter() - start_t) * 1000.0},
    )

    verdict = validate_prospective_plan(problem, plan)
    if not verdict.is_admissible:
        return Plan(
            status=SolutionStatus.TIMEOUT_NO_INCUMBENT,
            metadata={"explanation": f"Greedy plan failed prospective validation: {verdict.violations}"},
        )

    return plan
