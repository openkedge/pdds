"""Property-based testing with Hypothesis comparing Production LBBD vs Independent Exact Oracle."""
import pytest
from hypothesis import given, strategies as st, settings, seed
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


@settings(max_examples=15, deadline=5000)
@seed(20260919)
@given(
    c1=st.floats(min_value=1.0, max_value=20.0),
    c2=st.floats(min_value=1.0, max_value=20.0),
    c3=st.floats(min_value=1.0, max_value=20.0),
    lat1=st.floats(min_value=0.5, max_value=2.0),
    lat2=st.floats(min_value=0.5, max_value=2.0),
    life1=st.floats(min_value=5.0, max_value=20.0),
    life2=st.floats(min_value=5.0, max_value=20.0),
    k_max=st.sampled_from([None, 1, 2]),
)
def test_property_exact_oracle_agreement(c1, c2, c3, lat1, lat2, life1, life2, k_max):
    """Randomized bounded ASP instances must strictly yield identical optimality/feasibility."""
    obl1 = Obligation(id="w1", predicate="p1", accepted_evidence_classes=frozenset(["ev"]), quorum_cardinality=1, freshness_lifetime=15.0)
    obl2 = Obligation(id="w2", predicate="p2", accepted_evidence_classes=frozenset(["ev"]), quorum_cardinality=1, freshness_lifetime=15.0)

    # 3 operations
    op1 = AssuranceOperation(id="A", cost=round(c1, 2), nominal_latency=round(lat1, 1), conservative_latency=round(lat1, 1), evidence_lifetime=round(life1, 1), coverage=frozenset([("w1", "ev")]))
    op2 = AssuranceOperation(id="B", cost=round(c2, 2), nominal_latency=round(lat2, 1), conservative_latency=round(lat2, 1), evidence_lifetime=round(life2, 1), coverage=frozenset([("w2", "ev")]))
    op3 = AssuranceOperation(id="C", cost=round(c3, 2), nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, coverage=frozenset([("w1", "ev"), ("w2", "ev")]))

    tc = TemporalConstraints(t0=0.0, t_dead=10.0, delta_ready=0.1, delta_exec=0.5)
    budgets = ResourceBudgets(k_max=k_max)

    problem = ASPProblem(
        obligations={"w1": obl1, "w2": obl2},
        operations={"A": op1, "B": op2, "C": op3},
        budgets=budgets,
        temporal=tc,
    )

    prod_plan = solve_decomposed_aas(problem)
    oracle_plan = solve_exact_oracle(problem)

    assert prod_plan.is_feasible == oracle_plan.is_feasible, (
        f"Feasibility mismatch! Prod={prod_plan.status}, Oracle={oracle_plan.status}"
    )

    if prod_plan.is_feasible and oracle_plan.is_feasible:
        assert abs(prod_plan.total_cost - oracle_plan.total_cost) < 1e-3, (
            f"Cost optimality mismatch! Prod cost={prod_plan.total_cost}, Oracle cost={oracle_plan.total_cost}"
        )
        assert validate_prospective_plan(problem, prod_plan).is_admissible
        assert validate_prospective_plan(problem, oracle_plan).is_admissible
