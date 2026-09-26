"""Unit tests for Theorem 1 Completion-Aware Freshness."""
from aas.model import (
    Obligation,
    AssuranceOperation,
    ASPProblem,
    TemporalConstraints,
    Plan,
    SolutionStatus,
)
from aas.temporal.freshness import validate_prospective_freshness


def test_motivating_counterexample_freshness_collapse():
    """Counterexample from Section 4.1: latency 10s > lifespan 8s causes dispatch freshness collapse."""
    obl = Obligation(
        id="w_db",
        predicate="db_consistent",
        accepted_evidence_classes=frozenset(["receipt"]),
        freshness_lifetime=8.0,
    )
    op = AssuranceOperation(
        id="a_verify",
        nominal_latency=10.0,
        conservative_latency=10.0,
        evidence_lifetime=8.0,
        coverage=frozenset([("w_db", "receipt")]),
    )
    tc = TemporalConstraints(
        t0=0.0,
        t_dead=30.0,
        delta_ready=0.2,
        delta_exec=1.0,
        delta_verify=0.1,
        delta_mint=0.1,
    )
    problem = ASPProblem(
        obligations={"w_db": obl},
        operations={"a_verify": op},
        temporal=tc,
    )
    # Schedule starting at 0
    plan = Plan(
        status=SolutionStatus.FEASIBLE_NOT_PROVEN_OPTIMAL,
        selected_operations=frozenset(["a_verify"]),
        witness_assignments={"w_db": frozenset(["a_verify"])},
        start_times={"a_verify": 0.0},
        completion_times={"a_verify": 10.0},
        dispatch_time=10.2,
    )
    verdict = validate_prospective_freshness(problem, plan)
    # Earliest dispatch: 10 + 0.2 = 10.2
    # Expiration: 0 + 8.0 = 8.0, window ends at 10.2 + 1.0 = 11.2 > 8.0
    assert not verdict.is_valid
    assert any("THEOREM_1_DISPATCH_FRESHNESS_COLLAPSE" in v.violation_type for v in verdict.violations)


def test_long_running_non_witness_prerequisite():
    """Prerequisite takes 10s. Witness takes 1s with lifespan 4s."""
    obl = Obligation(
        id="w_check",
        predicate="p",
        accepted_evidence_classes=frozenset(["receipt"]),
        freshness_lifetime=4.0,
    )
    pre = AssuranceOperation(
        id="prep",
        nominal_latency=10.0,
        conservative_latency=10.0,
        evidence_lifetime=100.0,
    )
    witness = AssuranceOperation(
        id="probe",
        nominal_latency=1.0,
        conservative_latency=1.0,
        evidence_lifetime=4.0,
        prerequisites=frozenset(["prep"]),
        coverage=frozenset([("w_check", "receipt")]),
    )
    tc = TemporalConstraints(
        t0=0.0,
        t_dead=30.0,
        delta_ready=0.0,
        delta_exec=1.0,
    )
    problem = ASPProblem(
        obligations={"w_check": obl},
        operations={"prep": pre, "probe": witness},
        temporal=tc,
    )
    # If prep starts at 0, finishes at 10. probe starts at 10, finishes at 11.
    # Expiration of probe: 10 + 4 = 14.
    # Dispatch at 11, execution ends at 12 <= 14. Feasible!
    good_plan = Plan(
        status=SolutionStatus.FEASIBLE_NOT_PROVEN_OPTIMAL,
        selected_operations=frozenset(["prep", "probe"]),
        transitive_prerequisites=frozenset(["prep"]),
        witness_assignments={"w_check": frozenset(["probe"])},
        start_times={"prep": 0.0, "probe": 10.0},
        completion_times={"prep": 10.0, "probe": 11.0},
        dispatch_time=11.0,
    )
    good_verdict = validate_prospective_freshness(problem, good_plan)
    assert good_verdict.is_valid


def test_selected_unassigned_op_not_affecting_freshness():
    """Selected operation not assigned as witness does not constrain manifest freshness."""
    obl = Obligation(
        id="w_target",
        predicate="p",
        accepted_evidence_classes=frozenset(["receipt"]),
        freshness_lifetime=20.0,
    )
    w_op = AssuranceOperation(
        id="witness_op",
        nominal_latency=1.0,
        conservative_latency=1.0,
        evidence_lifetime=20.0,
        coverage=frozenset([("w_target", "receipt")]),
    )
    short_lived_other = AssuranceOperation(
        id="unassigned_short",
        nominal_latency=1.0,
        conservative_latency=1.0,
        evidence_lifetime=2.0,  # Very short lifespan, but NOT assigned as witness!
    )
    tc = TemporalConstraints(t0=0.0, t_dead=20.0, delta_ready=0.0, delta_exec=1.0)
    problem = ASPProblem(
        obligations={"w_target": obl},
        operations={"witness_op": w_op, "unassigned_short": short_lived_other},
        temporal=tc,
    )
    plan = Plan(
        status=SolutionStatus.FEASIBLE_NOT_PROVEN_OPTIMAL,
        selected_operations=frozenset(["witness_op", "unassigned_short"]),
        witness_assignments={"w_target": frozenset(["witness_op"])},
        start_times={"witness_op": 5.0, "unassigned_short": 0.0},
        completion_times={"witness_op": 6.0, "unassigned_short": 1.0},
        dispatch_time=6.0,
    )
    verdict = validate_prospective_freshness(problem, plan)
    # unassigned_short started at 0 and expired at 2. But target dispatch is 6.
    # Since it is unassigned, it does NOT cause witness expiration!
    assert verdict.is_valid
