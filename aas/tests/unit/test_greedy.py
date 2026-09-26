"""Unit tests for Progress-Based Greedy Heuristic."""
from aas.model import (
    Obligation,
    AssuranceOperation,
    ASPProblem,
    TemporalConstraints,
    SolutionStatus,
)
from aas.optimization.greedy import solve_greedy_heuristic


def test_greedy_avoids_correlated_trap():
    """Example from Section 5.6: cheap correlated pair vs independent verifier.
    Greedy with lambda_kappa=3.0 must select independent verifier."""
    obl = Obligation(
        id="w1",
        predicate="p",
        accepted_evidence_classes=frozenset(["ev"]),
        quorum_cardinality=2,
        efd_threshold=2,
        freshness_lifetime=20.0,
    )
    op1 = AssuranceOperation(
        id="A1",
        cost=0.01,
        nominal_latency=1.0,
        conservative_latency=1.0,
        evidence_lifetime=20.0,
        coverage=frozenset([("w1", "ev")]),
        exposure_set=frozenset(["f1"]),
    )
    op_cheap = AssuranceOperation(
        id="A_cheap",
        cost=0.01,
        nominal_latency=1.0,
        conservative_latency=1.0,
        evidence_lifetime=20.0,
        coverage=frozenset([("w1", "ev")]),
        exposure_set=frozenset(["f1"]),
    )
    op_indep = AssuranceOperation(
        id="A_indep",
        cost=0.03,
        nominal_latency=1.0,
        conservative_latency=1.0,
        evidence_lifetime=20.0,
        coverage=frozenset([("w1", "ev")]),
        exposure_set=frozenset(["f2"]),
    )
    problem = ASPProblem(
        obligations={"w1": obl},
        operations={"A1": op1, "A_cheap": op_cheap, "A_indep": op_indep},
        fault_domains=frozenset(["f1", "f2"]),
        temporal=TemporalConstraints(t0=0.0, t_dead=20.0),
    )
    plan = solve_greedy_heuristic(problem)
    assert plan.status == SolutionStatus.FEASIBLE_NOT_PROVEN_OPTIMAL
    assert "A_indep" in plan.selected_operations
