"""Completion-Aware Freshness Validation under Theorem 1."""
from __future__ import annotations
from typing import Mapping, Sequence
from pydantic import BaseModel, ConfigDict, Field
from aas.model.problem import ASPProblem
from aas.model.plan import Plan


class FreshnessViolation(BaseModel):
    operation_id: str
    obligation_id: str | None = None
    violation_type: str
    details: str

    model_config = ConfigDict(frozen=True)


class FreshnessVerdict(BaseModel):
    is_valid: bool
    earliest_legal_dispatch: float
    latest_legal_dispatch: float
    actual_dispatch: float
    slack: float = Field(..., description="latest_legal_dispatch - actual_dispatch (or dispatch window width)")
    violations: list[FreshnessViolation] = Field(default_factory=list)
    explanation: str

    model_config = ConfigDict(frozen=True)


def validate_prospective_freshness(
    problem: ASPProblem,
    plan: Plan,
) -> FreshnessVerdict:
    """Validate completion-aware freshness for a candidate plan in prospective mode.

    Implements Theorem 1:
      max_{a in V_req} C_pi(a) + delta_ready + delta_exec + epsilon_skew <= min_{e in W_all} (t_obs(e) + Delta t_eff(e))
    """
    tc = problem.temporal
    delta_ready = tc.delta_ready
    delta_exec = tc.delta_exec
    epsilon_skew = tc.epsilon_skew
    t_dead = tc.t_dead
    t0 = tc.t0

    violations: list[FreshnessViolation] = []

    # Identify witness-manifest operations
    manifest_ops: set[str] = set()
    for obl_id, w_set in plan.witness_assignments.items():
        manifest_ops.update(w_set)

    # Required operations V_req = Anc(V_manifest) cup V_manifest (plus any selected ops that must finish before dispatch)
    req_ops = set(problem.get_prerequisite_closure(manifest_ops))
    # Also include any operations explicitly marked in plan as selected
    req_ops.update(plan.selected_operations)

    if not req_ops:
        return FreshnessVerdict(
            is_valid=True,
            earliest_legal_dispatch=t0,
            latest_legal_dispatch=t_dead - delta_exec,
            actual_dispatch=plan.dispatch_time,
            slack=t_dead - delta_exec - plan.dispatch_time,
            explanation="Empty plan: trivially valid.",
        )

    # Check start times >= t0
    for op_id in req_ops:
        st = plan.start_times.get(op_id)
        if st is None:
            violations.append(FreshnessViolation(
                operation_id=op_id,
                violation_type="MISSING_SCHEDULE",
                details=f"Operation {op_id} is required but has no scheduled start time.",
            ))
        elif st < t0 - 1e-9:
            violations.append(FreshnessViolation(
                operation_id=op_id,
                violation_type="EPOCH_VIOLATION",
                details=f"Operation {op_id} start time {st} is earlier than epoch t_0 {t0}.",
            ))

    # Compute conservative completion times C_pi(a) = sigma_pi(a) + ell_hat(a)
    max_c = -float("inf")
    for op_id in req_ops:
        st = plan.start_times.get(op_id, t0)
        op = problem.operations.get(op_id)
        latency = op.conservative_latency if op else 0.0
        comp = st + latency
        if comp > max_c:
            max_c = comp

    earliest_dispatch = max_c + delta_ready

    # Compute latest legal dispatch based on assigned witness freshness
    min_exp_upper = float("inf")
    for obl_id, w_set in plan.witness_assignments.items():
        obl = problem.obligations.get(obl_id)
        if not obl:
            continue
        for op_id in w_set:
            op = problem.operations.get(op_id)
            if not op:
                continue
            st = plan.start_times.get(op_id, t0)
            # In conservative prospective mode, t_obs = sigma_pi(a)
            eff_life = min(obl.freshness_lifetime, op.evidence_lifetime)
            # Receipt expires at t_obs + eff_life - epsilon_skew
            # Must remain valid until t_dispatch + delta_exec
            # So t_dispatch <= t_obs + eff_life - epsilon_skew - delta_exec
            latest_for_witness = st + eff_life - epsilon_skew - delta_exec
            if latest_for_witness < min_exp_upper:
                min_exp_upper = latest_for_witness

    # Cap at deadline
    latest_legal_dispatch = min(min_exp_upper, t_dead - delta_exec)

    # Check Theorem 1 condition directly
    if earliest_dispatch > latest_legal_dispatch + 1e-9:
        violations.append(FreshnessViolation(
            operation_id="MANIFEST",
            violation_type="THEOREM_1_DISPATCH_FRESHNESS_COLLAPSE",
            details=(
                f"Earliest legal dispatch ({earliest_dispatch:.3f}) exceeds latest legal dispatch "
                f"({latest_legal_dispatch:.3f}). Validity intersection is empty. "
                f"Max completion: {max_c:.3f}, delta_ready: {delta_ready:.3f}, delta_exec: {delta_exec:.3f}, "
                f"min witness expiration limit: {min_exp_upper:.3f}."
            ),
        ))

    # Check actual planned dispatch time
    t_disp = plan.dispatch_time
    if t_disp < earliest_dispatch - 1e-9:
        violations.append(FreshnessViolation(
            operation_id="DISPATCH",
            violation_type="PREMATURE_DISPATCH",
            details=f"Target dispatch {t_disp:.3f} is before readiness threshold {earliest_dispatch:.3f}.",
        ))

    if t_disp + delta_exec > t_dead + 1e-9:
        violations.append(FreshnessViolation(
            operation_id="DISPATCH",
            violation_type="DEADLINE_EXCEEDED",
            details=f"Target dispatch + delta_exec ({t_disp + delta_exec:.3f}) exceeds deadline T_dead ({t_dead:.3f}).",
        ))

    for obl_id, w_set in plan.witness_assignments.items():
        obl = problem.obligations.get(obl_id)
        if not obl:
            continue
        for op_id in w_set:
            op = problem.operations.get(op_id)
            if not op:
                continue
            st = plan.start_times.get(op_id, t0)
            eff_life = min(obl.freshness_lifetime, op.evidence_lifetime)
            exp_time = st + eff_life - epsilon_skew
            if t_disp + delta_exec > exp_time + 1e-9:
                violations.append(FreshnessViolation(
                    operation_id=op_id,
                    obligation_id=obl_id,
                    violation_type="WITNESS_EXPIRED",
                    details=(
                        f"Witness {op_id} for obligation {obl_id} expires at {exp_time:.3f}, "
                        f"before execution window finishes at {t_disp + delta_exec:.3f}."
                    ),
                ))

    is_valid = len(violations) == 0
    slack = latest_legal_dispatch - max(t_disp, earliest_dispatch)

    explanation = (
        f"Freshness validated successfully. Dispatch window: [{earliest_dispatch:.3f}, {latest_legal_dispatch:.3f}], "
        f"target dispatch: {t_disp:.3f}, slack: {slack:.3f}."
        if is_valid
        else f"Freshness validation failed with {len(violations)} violation(s)."
    )

    return FreshnessVerdict(
        is_valid=is_valid,
        earliest_legal_dispatch=earliest_dispatch,
        latest_legal_dispatch=latest_legal_dispatch,
        actual_dispatch=t_disp,
        slack=slack,
        violations=violations,
        explanation=explanation,
    )


def validate_realized_freshness(
    actual_completions: Mapping[str, float],
    observation_timestamps: Mapping[str, float],
    witness_lifespans: Mapping[str, float],
    required_operations: Sequence[str],
    manifest_witnesses: Sequence[str],
    dispatch_time: float,
    temporal: TemporalConstraints,
) -> FreshnessVerdict:
    """Validate completion-aware freshness in realized runtime mode using observed receipts."""
    delta_ready = temporal.delta_ready
    delta_exec = temporal.delta_exec
    epsilon_skew = temporal.epsilon_skew
    t_dead = temporal.t_dead

    violations: list[FreshnessViolation] = []

    # Check readiness against actual completions of required operations
    max_c = -float("inf")
    for op_id in required_operations:
        c_act = actual_completions.get(op_id, 0.0)
        if c_act > max_c:
            max_c = c_act

    earliest_dispatch = max_c + delta_ready

    # Check witness receipt expirations on gateway clock
    min_exp_upper = float("inf")
    for w_id in manifest_witnesses:
        t_obs = observation_timestamps.get(w_id, 0.0)
        life = witness_lifespans.get(w_id, 0.0)
        exp_gw = t_obs + life - epsilon_skew - delta_exec
        if exp_gw < min_exp_upper:
            min_exp_upper = exp_gw

    latest_legal_dispatch = min(min_exp_upper, t_dead - delta_exec)

    if earliest_dispatch > latest_legal_dispatch + 1e-9:
        violations.append(FreshnessViolation(
            operation_id="REALIZED_MANIFEST",
            violation_type="THEOREM_1_DISPATCH_FRESHNESS_COLLAPSE",
            details=f"Realized completion readiness {earliest_dispatch:.3f} exceeds receipt expiration {latest_legal_dispatch:.3f}.",
        ))

    if dispatch_time < earliest_dispatch - 1e-9:
        violations.append(FreshnessViolation(
            operation_id="REALIZED_DISPATCH",
            violation_type="PREMATURE_DISPATCH",
            details=f"Realized dispatch {dispatch_time:.3f} is before readiness lead time {earliest_dispatch:.3f}.",
        ))

    for w_id in manifest_witnesses:
        t_obs = observation_timestamps.get(w_id, 0.0)
        life = witness_lifespans.get(w_id, 0.0)
        exp_gw = t_obs + life - epsilon_skew
        if dispatch_time + delta_exec > exp_gw + 1e-9:
            violations.append(FreshnessViolation(
                operation_id=w_id,
                violation_type="RECEIPT_EXPIRED_AT_GATEWAY",
                details=f"Receipt {w_id} expired at {exp_gw:.3f} on gateway clock before execution window ends ({dispatch_time + delta_exec:.3f}).",
            ))

    is_valid = len(violations) == 0
    slack = latest_legal_dispatch - max(dispatch_time, earliest_dispatch)

    return FreshnessVerdict(
        is_valid=is_valid,
        earliest_legal_dispatch=earliest_dispatch,
        latest_legal_dispatch=latest_legal_dispatch,
        actual_dispatch=dispatch_time,
        slack=slack,
        violations=violations,
        explanation="Realized freshness validated." if is_valid else f"Realized freshness failed: {len(violations)} violations.",
    )
