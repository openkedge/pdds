"""Unit tests for Fast Backward-JIT and Authoritative Temporal Feasibility Solver."""
from aas.model import (
    Obligation,
    AssuranceOperation,
    ASPProblem,
    ResourceBudgets,
    TemporalConstraints,
)
from aas.temporal.backward_jit import solve_backward_jit
from aas.temporal.authoritative_solver import solve_authoritative_temporal


def test_backward_jit_parallel_success():
    """Two parallel operations scheduled with K_max = infinity."""
    obl1 = Obligation(id="w1", predicate="p1", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=20.0)
    obl2 = Obligation(id="w2", predicate="p2", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=20.0)
    op_a = AssuranceOperation(id="A", nominal_latency=2.0, conservative_latency=2.0, evidence_lifetime=20.0, coverage=frozenset([("w1", "ev")]))
    op_b = AssuranceOperation(id="B", nominal_latency=3.0, conservative_latency=3.0, evidence_lifetime=20.0, coverage=frozenset([("w2", "ev")]))

    problem = ASPProblem(
        obligations={"w1": obl1, "w2": obl2},
        operations={"A": op_a, "B": op_b},
        temporal=TemporalConstraints(t0=0.0, t_dead=10.0),
    )
    res = solve_backward_jit(
        problem,
        selected_operations=frozenset(["A", "B"]),
        witness_assignments={"w1": frozenset(["A"]), "w2": frozenset(["B"])},
    )
    assert res.is_feasible
    assert "A" in res.start_times
    assert "B" in res.start_times


def test_backward_jit_fails_on_kmax_1_collision():
    """Two independent 1s operations with K_max = 1.
    Backward JIT attempts parallel placement at dispatch time and fails concurrency."""
    obl1 = Obligation(id="w1", predicate="p1", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=50.0)
    obl2 = Obligation(id="w2", predicate="p2", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=50.0)
    op_a = AssuranceOperation(id="A", nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=50.0, coverage=frozenset([("w1", "ev")]))
    op_b = AssuranceOperation(id="B", nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=50.0, coverage=frozenset([("w2", "ev")]))

    problem = ASPProblem(
        obligations={"w1": obl1, "w2": obl2},
        operations={"A": op_a, "B": op_b},
        budgets=ResourceBudgets(k_max=1),
        temporal=TemporalConstraints(t0=0.0, t_dead=10.0),
    )
    res_jit = solve_backward_jit(
        problem,
        selected_operations=frozenset(["A", "B"]),
        witness_assignments={"w1": frozenset(["A"]), "w2": frozenset(["B"])},
    )
    # Fast backward JIT fails because both ops are scheduled at the same time
    assert not res_jit.is_feasible


def test_authoritative_solver_sequentializes_kmax_1():
    """Authoritative solver must find: A: [0,1], B: [1,2], Dispatch: 2."""
    obl1 = Obligation(id="w1", predicate="p1", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=50.0)
    obl2 = Obligation(id="w2", predicate="p2", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=50.0)
    op_a = AssuranceOperation(id="A", nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=50.0, coverage=frozenset([("w1", "ev")]))
    op_b = AssuranceOperation(id="B", nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=50.0, coverage=frozenset([("w2", "ev")]))

    problem = ASPProblem(
        obligations={"w1": obl1, "w2": obl2},
        operations={"A": op_a, "B": op_b},
        budgets=ResourceBudgets(k_max=1),
        temporal=TemporalConstraints(t0=0.0, t_dead=10.0),
    )
    res_auth = solve_authoritative_temporal(
        problem,
        selected_operations=frozenset(["A", "B"]),
        witness_assignments={"w1": frozenset(["A"]), "w2": frozenset(["B"])},
    )
    assert res_auth.is_feasible
    st = res_auth.start_times
    assert abs(res_auth.dispatch_time - 2.0) < 1e-3
    assert (abs(st["A"] - 0.0) < 1e-3 and abs(st["B"] - 1.0) < 1e-3) or (abs(st["B"] - 0.0) < 1e-3 and abs(st["A"] - 1.0) < 1e-3)
