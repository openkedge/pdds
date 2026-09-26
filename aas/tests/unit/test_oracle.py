"""Unit tests for Independent Exact Oracle."""
from aas.model import (
    Obligation,
    AssuranceOperation,
    ASPProblem,
    ResourceBudgets,
    TemporalConstraints,
    SolutionStatus,
)
from aas.optimization.exact_oracle import solve_exact_oracle


def test_oracle_mandatory_prerequisite_cost_regression():
    """Verifier A costs 1 + P costing 100 (total 101).
    Verifier B costs 10 and requires no prerequisite.
    Oracle must select B."""
    obl = Obligation(
        id="w1",
        predicate="p",
        accepted_evidence_classes=frozenset(["ev"]),
        freshness_lifetime=20.0,
    )
    op_p = AssuranceOperation(
        id="P",
        cost=100.0,
        nominal_latency=1.0,
        conservative_latency=1.0,
        evidence_lifetime=50.0,
    )
    op_a = AssuranceOperation(
        id="A",
        cost=1.0,
        nominal_latency=1.0,
        conservative_latency=1.0,
        evidence_lifetime=20.0,
        prerequisites=frozenset(["P"]),
        coverage=frozenset([("w1", "ev")]),
    )
    op_b = AssuranceOperation(
        id="B",
        cost=10.0,
        nominal_latency=1.0,
        conservative_latency=1.0,
        evidence_lifetime=20.0,
        coverage=frozenset([("w1", "ev")]),
    )
    problem = ASPProblem(
        obligations={"w1": obl},
        operations={"P": op_p, "A": op_a, "B": op_b},
        temporal=TemporalConstraints(t0=0.0, t_dead=20.0),
    )
    plan = solve_exact_oracle(problem)
    assert plan.status == SolutionStatus.OPTIMAL
    assert plan.selected_operations == frozenset(["B"])
    assert plan.total_cost == 10.0


def test_oracle_mandatory_sequential_kmax_counterexample():
    """Two independent 1-second operations with long-lived evidence.
    Kmax = 1. Deadline permits sequential execution.
    Must find A: [0,1], B: [1,2], Dispatch: 2."""
    obl1 = Obligation(
        id="w1",
        predicate="p1",
        accepted_evidence_classes=frozenset(["ev"]),
        freshness_lifetime=50.0,
    )
    obl2 = Obligation(
        id="w2",
        predicate="p2",
        accepted_evidence_classes=frozenset(["ev"]),
        freshness_lifetime=50.0,
    )
    op_a = AssuranceOperation(
        id="A",
        cost=5.0,
        nominal_latency=1.0,
        conservative_latency=1.0,
        evidence_lifetime=50.0,
        coverage=frozenset([("w1", "ev")]),
    )
    op_b = AssuranceOperation(
        id="B",
        cost=5.0,
        nominal_latency=1.0,
        conservative_latency=1.0,
        evidence_lifetime=50.0,
        coverage=frozenset([("w2", "ev")]),
    )
    tc = TemporalConstraints(
        t0=0.0,
        t_dead=10.0,
        delta_ready=0.0,
        delta_exec=0.0,
    )
    problem = ASPProblem(
        obligations={"w1": obl1, "w2": obl2},
        operations={"A": op_a, "B": op_b},
        budgets=ResourceBudgets(k_max=1),
        temporal=tc,
    )
    plan = solve_exact_oracle(problem)
    assert plan.status == SolutionStatus.OPTIMAL
    assert plan.selected_operations == frozenset(["A", "B"])
    # One starts at 0 and finishes at 1, the other starts at 1 and finishes at 2
    s_a = plan.start_times["A"]
    s_b = plan.start_times["B"]
    assert (abs(s_a - 0.0) < 1e-3 and abs(s_b - 1.0) < 1e-3) or (abs(s_b - 0.0) < 1e-3 and abs(s_a - 1.0) < 1e-3)
    assert abs(plan.dispatch_time - 2.0) < 1e-3


def test_oracle_infeasible_quorum():
    """Obligation requires quorum 2, but only 1 eligible operation exists."""
    obl = Obligation(
        id="w1",
        predicate="p1",
        accepted_evidence_classes=frozenset(["ev"]),
        quorum_cardinality=2,
        freshness_lifetime=10.0,
    )
    op = AssuranceOperation(
        id="A",
        cost=1.0,
        nominal_latency=1.0,
        conservative_latency=1.0,
        evidence_lifetime=10.0,
        coverage=frozenset([("w1", "ev")]),
    )
    problem = ASPProblem(
        obligations={"w1": obl},
        operations={"A": op},
        temporal=TemporalConstraints(t0=0.0, t_dead=10.0),
    )
    plan = solve_exact_oracle(problem)
    assert plan.status == SolutionStatus.INFEASIBLE_PROVEN


def test_oracle_infeasible_efd():
    """Obligation requires kappa_E >= 2, but only correlated verifiers exist."""
    obl = Obligation(
        id="w1",
        predicate="p1",
        accepted_evidence_classes=frozenset(["ev"]),
        quorum_cardinality=2,
        efd_threshold=2,
        freshness_lifetime=10.0,
    )
    op1 = AssuranceOperation(
        id="A1",
        cost=1.0,
        nominal_latency=1.0,
        conservative_latency=1.0,
        evidence_lifetime=10.0,
        coverage=frozenset([("w1", "ev")]),
        exposure_set=frozenset(["f_shared"]),
    )
    op2 = AssuranceOperation(
        id="A2",
        cost=1.0,
        nominal_latency=1.0,
        conservative_latency=1.0,
        evidence_lifetime=10.0,
        coverage=frozenset([("w1", "ev")]),
        exposure_set=frozenset(["f_shared"]),
    )
    problem = ASPProblem(
        obligations={"w1": obl},
        operations={"A1": op1, "A2": op2},
        fault_domains=frozenset(["f_shared", "f_other"]),
        temporal=TemporalConstraints(t0=0.0, t_dead=10.0),
    )
    plan = solve_exact_oracle(problem)
    assert plan.status == SolutionStatus.INFEASIBLE_PROVEN
