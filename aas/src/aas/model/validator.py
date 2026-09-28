"""Prospective Plan Admissibility Validator (Definition 4)."""
from __future__ import annotations
from typing import Sequence
from pydantic import BaseModel, ConfigDict, Field
from aas.model.problem import ASPProblem
from aas.model.plan import Plan
from aas.epistemic.diversity import validate_efd_diversity
from aas.temporal.freshness import validate_prospective_freshness


class AdmissibilityVerdict(BaseModel):
    is_admissible: bool
    violations: list[str] = Field(default_factory=list)
    cost: float = 0.0
    tokens: int = 0
    risk: float = 0.0
    latency: float = 0.0
    max_concurrency: int = 0
    explanation: str = ""

    model_config = ConfigDict(frozen=True)


def validate_prospective_plan(problem: ASPProblem, plan: Plan) -> AdmissibilityVerdict:
    """Rigorous prospective admissibility validation implementing Definition 4."""
    violations: list[str] = []

    # 1. Prerequisite Closure Invariant
    # For every operation in selected_operations, its prerequisites must be in selected_operations
    for op_id in plan.selected_operations:
        op = problem.operations.get(op_id)
        if not op:
            violations.append(f"Selected operation {op_id} does not exist in operations catalogue.")
            continue
        for pre_id in op.prerequisites:
            if pre_id not in plan.selected_operations:
                violations.append(
                    f"Selected operation {op_id} missing required prerequisite {pre_id} in selected operations."
                )

    # All witness operations must be in selected_operations
    manifest_ops: set[str] = set()
    for obl_id, witnesses in plan.witness_assignments.items():
        for wid in witnesses:
            manifest_ops.add(wid)
            if wid not in plan.selected_operations:
                violations.append(f"Witness operation {wid} assigned to obligation {obl_id} is not in selected operations.")

    # 2. Quorum and Eligibility Invariants
    for obl_id, obl in problem.obligations.items():
        assigned = plan.witness_assignments.get(obl_id, frozenset())
        if len(assigned) < obl.quorum_cardinality:
            violations.append(
                f"Obligation {obl_id} requires quorum {obl.quorum_cardinality}, but only {len(assigned)} assigned."
            )
        for wid in assigned:
            if not problem.check_eligibility(wid, obl_id):
                violations.append(f"Operation {wid} is not eligible to satisfy obligation {obl_id}.")

    # 3. Epistemic Diversity Cut Invariants
    exposure_map = {op_id: problem.get_exposure_set(op_id) for op_id in problem.operations}
    for obl_id, obl in problem.obligations.items():
        assigned = plan.witness_assignments.get(obl_id, frozenset())
        efd_res = validate_efd_diversity(
            witness_ids=assigned,
            exposure_map=exposure_map,
            fault_domain_universe=problem.fault_domains,
            required_threshold=obl.efd_threshold,
            quorum_cardinality=obl.quorum_cardinality,
        )
        if not efd_res.is_valid:
            violations.append(
                f"Obligation {obl_id} violates EFD diversity: kappa_E = {efd_res.kappa_e} < {obl.efd_threshold}. {efd_res.explanation}"
            )

    # 4. Precedence Constraints
    for op_id in plan.selected_operations:
        op = problem.operations.get(op_id)
        if not op:
            continue
        st_op = plan.start_times.get(op_id)
        if st_op is None:
            violations.append(f"Operation {op_id} missing scheduled start time.")
            continue
        for pre_id in op.prerequisites:
            st_pre = plan.start_times.get(pre_id)
            pre_op = problem.operations.get(pre_id)
            if st_pre is None or pre_op is None:
                continue
            comp_pre = st_pre + pre_op.conservative_latency
            if comp_pre > st_op + 1e-9:
                violations.append(
                    f"Precedence violation: prerequisite {pre_id} completes at {comp_pre:.3f}, "
                    f"after dependent {op_id} starts at {st_op:.3f}."
                )

    # 5. Resource Accounting and Budgets (Each selected operation charged exactly once!)
    tot_cost = sum(problem.operations[op_id].cost for op_id in plan.selected_operations if op_id in problem.operations)
    tot_tokens = sum(problem.operations[op_id].tokens for op_id in plan.selected_operations if op_id in problem.operations)
    tot_risk = sum(problem.operations[op_id].risk for op_id in plan.selected_operations if op_id in problem.operations)
    latency = plan.dispatch_time - problem.temporal.t0

    b = problem.budgets
    if tot_cost > b.cost_budget + 1e-9:
        violations.append(f"Financial budget exceeded: total cost {tot_cost:.2f} > budget {b.cost_budget:.2f}.")
    if tot_tokens > b.token_budget:
        violations.append(f"Token budget exceeded: total tokens {tot_tokens} > budget {b.token_budget}.")
    if tot_risk > b.risk_budget + 1e-9:
        violations.append(f"Risk budget exceeded: total risk {tot_risk:.2f} > budget {b.risk_budget:.2f}.")
    if latency > b.max_latency + 1e-9:
        violations.append(f"Latency budget exceeded: latency {latency:.3f} > budget {b.max_latency:.3f}.")

    # 6. Concurrency Invariant K_max
    max_concurrent = 0
    if plan.selected_operations:
        # Evaluate time intervals
        time_points: set[float] = set()
        for op_id in plan.selected_operations:
            st = plan.start_times.get(op_id, problem.temporal.t0)
            op = problem.operations.get(op_id)
            lat = op.conservative_latency if op else 0.0
            time_points.add(st)
            time_points.add(st + lat)

        sorted_times = sorted(list(time_points))
        # Test active ops in each subinterval [t_i, t_{i+1})
        for i in range(len(sorted_times) - 1):
            t_mid = (sorted_times[i] + sorted_times[i+1]) / 2.0
            count = 0
            for op_id in plan.selected_operations:
                st = plan.start_times.get(op_id, problem.temporal.t0)
                op = problem.operations.get(op_id)
                lat = op.conservative_latency if op else 0.0
                if st <= t_mid < st + lat:
                    count += 1
            if count > max_concurrent:
                max_concurrent = count

        if b.k_max is not None and max_concurrent > b.k_max:
            violations.append(
                f"Concurrency limit violated: peak concurrency {max_concurrent} exceeds K_max {b.k_max}."
            )

    # 7. Freshness and Dispatch Feasibility (Theorem 1)
    freshness_res = validate_prospective_freshness(problem, plan)
    if not freshness_res.is_valid:
        for viol in freshness_res.violations:
            violations.append(f"Freshness invariant violated ({viol.violation_type}): {viol.details}")

    is_admissible = len(violations) == 0
    explanation = "Plan is prospectively admissible." if is_admissible else f"Plan is inadmissible: {len(violations)} violations."

    return AdmissibilityVerdict(
        is_admissible=is_admissible,
        violations=violations,
        cost=tot_cost,
        tokens=tot_tokens,
        risk=tot_risk,
        latency=latency,
        max_concurrency=max_concurrent,
        explanation=explanation,
    )
