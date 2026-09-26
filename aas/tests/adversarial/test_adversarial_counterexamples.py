"""Adversarial test cases and minimized counterexamples against naive scheduling."""
import pytest
from aas.model import (
    Obligation,
    AssuranceOperation,
    ASPProblem,
    ResourceBudgets,
    TemporalConstraints,
    SolutionStatus,
)
from aas.optimization.decomposition import solve_decomposed_aas
from aas.optimization.exact_oracle import solve_exact_oracle
from aas.model.validator import validate_prospective_plan


def test_adversarial_hidden_transitive_prerequisite_cost():
    """Adversarial instance: A cheap primary verifier ($1) requires a chain of prerequisites
    totaling $500. An alternative independent verifier costs $50 with no prerequisites.
    Solver must not fall for the cheap primary verifier trap."""
    obl = Obligation(id="w1", predicate="p", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=50.0)

    # Prerequisite chain: P3 -> P2 -> P1 -> V_trap
    p3 = AssuranceOperation(id="P3", cost=200.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=100.0)
    p2 = AssuranceOperation(id="P2", cost=200.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=100.0, prerequisites=frozenset(["P3"]))
    p1 = AssuranceOperation(id="P1", cost=100.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=100.0, prerequisites=frozenset(["P2"]))
    v_trap = AssuranceOperation(id="V_trap", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=50.0, prerequisites=frozenset(["P1"]), coverage=frozenset([("w1", "ev")]))

    # Honest alternative
    v_honest = AssuranceOperation(id="V_honest", cost=50.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=50.0, coverage=frozenset([("w1", "ev")]))

    problem = ASPProblem(
        obligations={"w1": obl},
        operations={"P3": p3, "P2": p2, "P1": p1, "V_trap": v_trap, "V_honest": v_honest},
        temporal=TemporalConstraints(t0=0.0, t_dead=30.0),
    )

    prod_plan = solve_decomposed_aas(problem)
    oracle_plan = solve_exact_oracle(problem)

    assert prod_plan.status == oracle_plan.status == SolutionStatus.OPTIMAL
    assert prod_plan.total_cost == oracle_plan.total_cost == 50.0
    assert prod_plan.selected_operations == frozenset(["V_honest"])


def test_adversarial_shared_prerequisite_diamond():
    """Diamond prerequisite structure:
          P_root ($10)
          /        \\
       P_left ($5)  P_right ($5)
          \\        /
          V_target ($2)
    All 4 ops selected for single obligation. Total cost must be 10 + 5 + 5 + 2 = 22."""
    obl = Obligation(id="w1", predicate="p", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=50.0)
    p_root = AssuranceOperation(id="P_root", cost=10.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=50.0)
    p_left = AssuranceOperation(id="P_left", cost=5.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=50.0, prerequisites=frozenset(["P_root"]))
    p_right = AssuranceOperation(id="P_right", cost=5.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=50.0, prerequisites=frozenset(["P_root"]))
    v_target = AssuranceOperation(id="V_target", cost=2.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=50.0, prerequisites=frozenset(["P_left", "P_right"]), coverage=frozenset([("w1", "ev")]))

    problem = ASPProblem(
        obligations={"w1": obl},
        operations={"P_root": p_root, "P_left": p_left, "P_right": p_right, "V_target": v_target},
        temporal=TemporalConstraints(t0=0.0, t_dead=30.0),
    )

    prod_plan = solve_decomposed_aas(problem)
    oracle_plan = solve_exact_oracle(problem)

    assert prod_plan.status == oracle_plan.status == SolutionStatus.OPTIMAL
    assert prod_plan.total_cost == oracle_plan.total_cost == 22.0
    assert prod_plan.selected_operations == frozenset(["P_root", "P_left", "P_right", "V_target"])
    assert validate_prospective_plan(problem, prod_plan).is_admissible
