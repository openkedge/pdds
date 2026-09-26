"""Unit tests for LBBD Decomposition and Sound Conflict Cuts."""
from aas.model import (
    Obligation,
    AssuranceOperation,
    ASPProblem,
    TemporalConstraints,
    SolutionStatus,
)
from aas.optimization.decomposition import solve_decomposed_aas
from aas.temporal.backward_jit import TemporalScheduleResult


def test_alternative_witness_relief_counterexample():
    """Counterexample 1 (Section 5): An unsound operation cut would ban A1.
    A sound assignment cut removes only (A1, w1), allowing A1 to be chosen for w3,
    and A3 to be chosen for w1."""
    obl1 = Obligation(id="w1", predicate="p1", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=3.0)
    obl2 = Obligation(id="w2", predicate="p2", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=20.0)
    obl3 = Obligation(id="w3", predicate="p3", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=45.0)

    # A1 has latency 8s (incompatible with w1 which has lifetime 3s, but compatible with w3)
    # A1 is cheap ($1)
    op_a1 = AssuranceOperation(
        id="A1",
        cost=1.0,
        nominal_latency=8.0,
        conservative_latency=8.0,
        evidence_lifetime=45.0,
        coverage=frozenset([("w1", "ev"), ("w3", "ev")]),
    )
    # A2 satisfies w2
    op_a2 = AssuranceOperation(
        id="A2",
        cost=2.0,
        nominal_latency=1.0,
        conservative_latency=1.0,
        evidence_lifetime=20.0,
        coverage=frozenset([("w2", "ev")]),
    )
    # A3 satisfies w1 with fast latency (1s), but costs slightly more ($4)
    op_a3 = AssuranceOperation(
        id="A3",
        cost=4.0,
        nominal_latency=1.0,
        conservative_latency=1.0,
        evidence_lifetime=10.0,
        coverage=frozenset([("w1", "ev")]),
    )

    problem = ASPProblem(
        obligations={"w1": obl1, "w2": obl2, "w3": obl3},
        operations={"A1": op_a1, "A2": op_a2, "A3": op_a3},
        temporal=TemporalConstraints(t0=0.0, t_dead=20.0),
    )

    plan = solve_decomposed_aas(problem)
    assert plan.status == SolutionStatus.OPTIMAL
    # Optimal plan should select A1 (for w3), A2 (for w2), and A3 (for w1)
    assert plan.selected_operations == frozenset(["A1", "A2", "A3"])
    assert plan.witness_assignments["w1"] == frozenset(["A3"])
    assert plan.witness_assignments["w2"] == frozenset(["A2"])
    assert plan.witness_assignments["w3"] == frozenset(["A1"])
    assert len(plan.conflict_trace) > 0  # Confirms that initial infeasible assignment (A1->w1) was pruned via cut


def test_uncertified_temporal_failure_is_indeterminate(monkeypatch):
    """Heuristic failure alone must not eliminate a feasible portfolio."""
    from aas.optimization import decomposition

    problem = ASPProblem(
        obligations={"w": Obligation(
            id="w", predicate="p", accepted_evidence_classes=frozenset(["ev"]),
            freshness_lifetime=20.0,
        )},
        operations={"a": AssuranceOperation(
            id="a", cost=1.0, nominal_latency=1.0,
            conservative_latency=1.0, evidence_lifetime=20.0,
            coverage=frozenset([("w", "ev")]),
        )},
        temporal=TemporalConstraints(t0=0.0, t_dead=10.0),
    )
    monkeypatch.setattr(
        decomposition, "solve_authoritative_temporal",
        lambda **kwargs: TemporalScheduleResult(is_feasible=False, failure_reason="search exhausted"),
    )

    plan = solve_decomposed_aas(problem)
    assert plan.status == SolutionStatus.INDETERMINATE
    assert not plan.conflict_trace


def test_previous_oracle_disagreements_now_find_plans():
    """Three bounded PostgreSQL cases previously lost feasible orderings."""
    from experiments.scenarios.benchmark import generate_benchmark_instance
    from aas.model.validator import validate_prospective_plan

    for index in (0, 9, 15):
        problem = generate_benchmark_instance(
            scenario_type="postgres", seed=4000 + index, instance_index=index,
            kappa_E_target=2, inject_faults=False,
        ).problem
        plan = solve_decomposed_aas(problem)
        assert plan.status == SolutionStatus.OPTIMAL
        assert validate_prospective_plan(problem, plan).is_admissible


def test_both_certified_cut_types_recover_oracle_feasible_alternatives():
    from experiments.exp_refinement_cuts import make_case
    from aas.optimization.exact_oracle import solve_exact_oracle

    expected = {
        "lifetime": "CERTIFIED_WITNESS_LIFETIME",
        "precedence": "STRUCTURAL_PRECEDENCE",
    }
    for kind, cut_type in expected.items():
        problem = make_case(kind, 6000)
        plan = solve_decomposed_aas(problem)
        oracle = solve_exact_oracle(problem)
        assert plan.status == oracle.status == SolutionStatus.OPTIMAL
        assert plan.total_cost == oracle.total_cost
        assert plan.selected_operations == frozenset({"alternative"})
        assert [cut["cut_type"] for cut in plan.conflict_trace] == [cut_type]
