"""Unit tests for Master 0-1 ILP Solver."""
from aas.model import (
    Obligation,
    AssuranceOperation,
    ASPProblem,
    ResourceBudgets,
    TemporalConstraints,
    SolutionStatus,
)
from aas.optimization.master_ilp import MasterILPSolver


def test_master_prerequisite_regression():
    """Verifier A costs 1 + P costing 100. Verifier B costs 10.
    Both satisfy obligation. Master ILP must select B."""
    obl = Obligation(id="w1", predicate="p", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=20.0)
    op_p = AssuranceOperation(id="P", cost=100.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=50.0)
    op_a = AssuranceOperation(id="A", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, prerequisites=frozenset(["P"]), coverage=frozenset([("w1", "ev")]))
    op_b = AssuranceOperation(id="B", cost=10.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, coverage=frozenset([("w1", "ev")]))

    problem = ASPProblem(
        obligations={"w1": obl},
        operations={"P": op_p, "A": op_a, "B": op_b},
        temporal=TemporalConstraints(t0=0.0, t_dead=20.0),
    )
    solver = MasterILPSolver(problem)
    res = solver.solve()
    assert res.status == SolutionStatus.OPTIMAL
    assert res.candidate.selected_operations == frozenset(["B"])
    assert res.candidate.cost == 10.0


def test_master_shared_prerequisite_charged_once():
    """V1 costs 5, V2 costs 5. Both require shared prerequisite P costing 20.
    Obligation requires quorum 2. Total cost must be 5 + 5 + 20 = 30, NOT 50."""
    obl = Obligation(id="w1", predicate="p", accepted_evidence_classes=frozenset(["ev"]), quorum_cardinality=2, freshness_lifetime=20.0)
    op_p = AssuranceOperation(id="P", cost=20.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=50.0)
    op_v1 = AssuranceOperation(id="V1", cost=5.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, prerequisites=frozenset(["P"]), coverage=frozenset([("w1", "ev")]))
    op_v2 = AssuranceOperation(id="V2", cost=5.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, prerequisites=frozenset(["P"]), coverage=frozenset([("w1", "ev")]))

    problem = ASPProblem(
        obligations={"w1": obl},
        operations={"P": op_p, "V1": op_v1, "V2": op_v2},
        temporal=TemporalConstraints(t0=0.0, t_dead=20.0),
    )
    solver = MasterILPSolver(problem)
    res = solver.solve()
    assert res.status == SolutionStatus.OPTIMAL
    assert res.candidate.selected_operations == frozenset(["P", "V1", "V2"])
    assert res.candidate.cost == 30.0


def test_master_multi_obligation_coverage_single_charge():
    """Operation V ($15) covers both Obligation 1 and Obligation 2.
    Cost must be 15, not double-counted."""
    obl1 = Obligation(id="w1", predicate="p1", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=20.0)
    obl2 = Obligation(id="w2", predicate="p2", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=20.0)
    op_v = AssuranceOperation(
        id="V",
        cost=15.0,
        nominal_latency=1.0,
        conservative_latency=1.0,
        evidence_lifetime=20.0,
        coverage=frozenset([("w1", "ev"), ("w2", "ev")]),
    )
    problem = ASPProblem(
        obligations={"w1": obl1, "w2": obl2},
        operations={"V": op_v},
        temporal=TemporalConstraints(t0=0.0, t_dead=20.0),
    )
    solver = MasterILPSolver(problem)
    res = solver.solve()
    assert res.status == SolutionStatus.OPTIMAL
    assert res.candidate.selected_operations == frozenset(["V"])
    assert res.candidate.cost == 15.0


def test_master_consequential_unsupported():
    """Consequential operation returns SolutionStatus.UNSUPPORTED."""
    obl = Obligation(id="w1", predicate="p", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=20.0)
    op = AssuranceOperation(
        id="probe_conseq",
        cost=1.0,
        nominal_latency=1.0,
        conservative_latency=1.0,
        evidence_lifetime=20.0,
        is_consequential=True,
        coverage=frozenset([("w1", "ev")]),
    )
    problem = ASPProblem(
        obligations={"w1": obl},
        operations={"probe_conseq": op},
        temporal=TemporalConstraints(t0=0.0, t_dead=20.0),
    )
    solver = MasterILPSolver(problem)
    res = solver.solve()
    assert res.status == SolutionStatus.UNSUPPORTED


def test_cut_above_quorum_is_proven_infeasible():
    obl = Obligation(
        id="w", predicate="p", accepted_evidence_classes=frozenset({"ev"}),
        quorum_cardinality=2, efd_threshold=3, freshness_lifetime=10.0,
    )
    ops = {
        f"a{i}": AssuranceOperation(
            id=f"a{i}", cost=1.0, nominal_latency=1.0,
            conservative_latency=1.0, evidence_lifetime=10.0,
            exposure_set=frozenset({f"f{i}"}), coverage=frozenset({("w", "ev")}),
        ) for i in range(3)
    }
    problem = ASPProblem(
        obligations={"w": obl}, operations=ops,
        fault_domains=frozenset({"f0", "f1", "f2"}),
        temporal=TemporalConstraints(t_dead=10.0),
    )
    result = MasterILPSolver(problem).solve()
    assert result.status == SolutionStatus.INFEASIBLE_PROVEN
