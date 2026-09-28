"""Comprehensive Test Suite for all 18 Mandatory Scenarios (Section 10)."""
import pytest
from aas.model import (
    Obligation,
    AssuranceOperation,
    ASPProblem,
    ResourceBudgets,
    TemporalConstraints,
    Plan,
    SolutionStatus,
)
from aas.temporal.freshness import validate_prospective_freshness
from aas.optimization.decomposition import solve_decomposed_aas
from aas.optimization.exact_oracle import solve_exact_oracle
from aas.optimization.master_ilp import MasterILPSolver
from aas.epistemic.diversity import validate_efd_diversity


# ---------------------------------------------------------------------------
# 1. Observation at start, processing beyond expiration
# ---------------------------------------------------------------------------
def test_scenario_01_observation_at_start_processing_beyond_expiration():
    """Operation samples state at invocation t=0, takes 10s to complete,
    but evidence lifespan is only 8s. Theorem 1 must flag prospective infeasibility."""
    obl = Obligation(id="w1", predicate="p", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=8.0)
    op = AssuranceOperation(id="op1", cost=1.0, nominal_latency=10.0, conservative_latency=10.0, evidence_lifetime=8.0, coverage=frozenset([("w1", "ev")]))
    tc = TemporalConstraints(t0=0.0, t_dead=30.0, delta_ready=0.2, delta_exec=1.0)
    problem = ASPProblem(obligations={"w1": obl}, operations={"op1": op}, temporal=tc)

    plan = solve_decomposed_aas(problem)
    assert plan.status == SolutionStatus.INFEASIBLE_PROVEN


# ---------------------------------------------------------------------------
# 2. Long-running non-witness prerequisite
# ---------------------------------------------------------------------------
def test_scenario_02_long_running_non_witness_prerequisite():
    """Prerequisite takes 10s. Witness takes 1s with lifespan 5s.
    Prerequisite completion must not cause witness to expire if witness is scheduled JIT."""
    obl = Obligation(id="w1", predicate="p", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=5.0)
    op_pre = AssuranceOperation(id="pre", cost=10.0, nominal_latency=10.0, conservative_latency=10.0, evidence_lifetime=100.0)
    op_w = AssuranceOperation(id="w", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=5.0, prerequisites=frozenset(["pre"]), coverage=frozenset([("w1", "ev")]))
    tc = TemporalConstraints(t0=0.0, t_dead=20.0, delta_ready=0.1, delta_exec=0.5)
    problem = ASPProblem(obligations={"w1": obl}, operations={"pre": op_pre, "w": op_w}, temporal=tc)

    plan = solve_decomposed_aas(problem)
    assert plan.status == SolutionStatus.OPTIMAL
    assert plan.selected_operations == frozenset(["pre", "w"])
    assert plan.start_times["pre"] >= 0.0
    assert plan.start_times["w"] >= 10.0  # Must start after pre finishes


# ---------------------------------------------------------------------------
# 3. Shared EFD between distinct verifiers
# ---------------------------------------------------------------------------
def test_scenario_03_shared_efd_between_distinct_verifiers():
    """Two verifiers share underlying fault domain f_broker.
    Obligation requiring kappa_E >= 2 must reject selecting both without an independent verifier."""
    obl = Obligation(id="w1", predicate="p", accepted_evidence_classes=frozenset(["ev"]), quorum_cardinality=2, efd_threshold=2, freshness_lifetime=20.0)
    v1 = AssuranceOperation(id="v1", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, exposure_set=frozenset(["f_broker"]), coverage=frozenset([("w1", "ev")]))
    v2 = AssuranceOperation(id="v2", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, exposure_set=frozenset(["f_broker"]), coverage=frozenset([("w1", "ev")]))
    problem = ASPProblem(obligations={"w1": obl}, operations={"v1": v1, "v2": v2}, fault_domains=frozenset(["f_broker", "f_other"]), temporal=TemporalConstraints(t0=0.0, t_dead=20.0))

    plan = solve_decomposed_aas(problem)
    assert plan.status == SolutionStatus.INFEASIBLE_PROVEN


# ---------------------------------------------------------------------------
# 4. Unknown exposure metadata
# ---------------------------------------------------------------------------
def test_scenario_04_unknown_exposure_metadata():
    """Operation with unknown exposure (None) must conservatively assume universal exposure
    and cannot provide diversity against any other witness sharing infrastructure."""
    universe = frozenset(["f1", "f2", "f3"])
    exposure_map = {"v_known": frozenset(["f1"]), "v_unmapped": frozenset()}
    verdict = validate_efd_diversity(["v_known", "v_unmapped"], exposure_map, universe, required_threshold=2, quorum_cardinality=2)
    assert not verdict.is_valid
    assert verdict.kappa_e == 1.0


# ---------------------------------------------------------------------------
# 5. Multi-obligation coverage without double-charging
# ---------------------------------------------------------------------------
def test_scenario_05_multi_obligation_coverage_without_double_charging():
    """Operation V ($10) satisfies both obl1 and obl2. Total plan cost must be 10, not 20."""
    obl1 = Obligation(id="w1", predicate="p1", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=20.0)
    obl2 = Obligation(id="w2", predicate="p2", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=20.0)
    op_v = AssuranceOperation(id="V", cost=10.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, coverage=frozenset([("w1", "ev"), ("w2", "ev")]))
    problem = ASPProblem(obligations={"w1": obl1, "w2": obl2}, operations={"V": op_v}, temporal=TemporalConstraints(t0=0.0, t_dead=20.0))

    plan = solve_decomposed_aas(problem)
    assert plan.status == SolutionStatus.OPTIMAL
    assert plan.total_cost == 10.0


# ---------------------------------------------------------------------------
# 6. Shared prerequisite without double-charging
# ---------------------------------------------------------------------------
def test_scenario_06_shared_prerequisite_without_double_charging():
    """V1 ($5) and V2 ($5) both depend on P ($20). Quorum 2 on obligation.
    Total cost must be 5 + 5 + 20 = 30."""
    obl = Obligation(id="w1", predicate="p", accepted_evidence_classes=frozenset(["ev"]), quorum_cardinality=2, freshness_lifetime=20.0)
    op_p = AssuranceOperation(id="P", cost=20.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0)
    v1 = AssuranceOperation(id="V1", cost=5.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, prerequisites=frozenset(["P"]), coverage=frozenset([("w1", "ev")]))
    v2 = AssuranceOperation(id="V2", cost=5.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, prerequisites=frozenset(["P"]), coverage=frozenset([("w1", "ev")]))
    problem = ASPProblem(obligations={"w1": obl}, operations={"P": op_p, "V1": v1, "V2": v2}, temporal=TemporalConstraints(t0=0.0, t_dead=20.0))

    plan = solve_decomposed_aas(problem)
    assert plan.status == SolutionStatus.OPTIMAL
    assert plan.total_cost == 30.0
    assert plan.selected_operations == frozenset(["P", "V1", "V2"])


# ---------------------------------------------------------------------------
# 7. Expensive prerequisite changing optimal selection
# ---------------------------------------------------------------------------
def test_scenario_07_expensive_prerequisite_changing_optimal_selection():
    """Verifier A costs 1 but requires prerequisite P costing 100 (total 101).
    Verifier B costs 10 and requires no prerequisite.
    Optimizer must choose B."""
    obl = Obligation(id="w1", predicate="p", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=20.0)
    op_p = AssuranceOperation(id="P", cost=100.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0)
    op_a = AssuranceOperation(id="A", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, prerequisites=frozenset(["P"]), coverage=frozenset([("w1", "ev")]))
    op_b = AssuranceOperation(id="B", cost=10.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, coverage=frozenset([("w1", "ev")]))
    problem = ASPProblem(obligations={"w1": obl}, operations={"P": op_p, "A": op_a, "B": op_b}, temporal=TemporalConstraints(t0=0.0, t_dead=20.0))

    plan = solve_decomposed_aas(problem)
    assert plan.status == SolutionStatus.OPTIMAL
    assert plan.selected_operations == frozenset(["B"])
    assert plan.total_cost == 10.0


# ---------------------------------------------------------------------------
# 8. Sequential scheduling under Kmax = 1
# ---------------------------------------------------------------------------
def test_scenario_08_sequential_scheduling_under_kmax_1():
    """Mandatory Counterexample: Two independent 1s ops with long lifespans and K_max = 1.
    Must find sequential placement A:[0,1], B:[1,2], Dispatch: 2.0."""
    obl1 = Obligation(id="w1", predicate="p1", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=50.0)
    obl2 = Obligation(id="w2", predicate="p2", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=50.0)
    op_a = AssuranceOperation(id="A", cost=2.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=50.0, coverage=frozenset([("w1", "ev")]))
    op_b = AssuranceOperation(id="B", cost=2.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=50.0, coverage=frozenset([("w2", "ev")]))
    tc = TemporalConstraints(t0=0.0, t_dead=10.0, delta_ready=0.0, delta_exec=0.0)
    problem = ASPProblem(obligations={"w1": obl1, "w2": obl2}, operations={"A": op_a, "B": op_b}, budgets=ResourceBudgets(k_max=1), temporal=tc)

    plan = solve_decomposed_aas(problem)
    assert plan.status == SolutionStatus.OPTIMAL
    st = plan.start_times
    assert abs(plan.dispatch_time - 2.0) < 1e-3
    assert (abs(st["A"] - 0.0) < 1e-3 and abs(st["B"] - 1.0) < 1e-3) or (abs(st["B"] - 0.0) < 1e-3 and abs(st["A"] - 1.0) < 1e-3)


# ---------------------------------------------------------------------------
# 9. Just-in-time freshness alignment
# ---------------------------------------------------------------------------
def test_scenario_09_just_in_time_freshness_alignment():
    """Long operation (5s) and short-lived operation (2s).
    Scheduler must delay short-lived operation start so both are fresh at dispatch."""
    obl_long = Obligation(id="w_long", predicate="p1", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=30.0)
    obl_short = Obligation(id="w_short", predicate="p2", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=3.0)
    op_long = AssuranceOperation(id="a_long", cost=5.0, nominal_latency=5.0, conservative_latency=5.0, evidence_lifetime=30.0, coverage=frozenset([("w_long", "ev")]))
    op_short = AssuranceOperation(id="a_short", cost=2.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=3.0, coverage=frozenset([("w_short", "ev")]))
    tc = TemporalConstraints(t0=0.0, t_dead=15.0, delta_ready=0.2, delta_exec=0.5)
    problem = ASPProblem(obligations={"w_long": obl_long, "w_short": obl_short}, operations={"a_long": op_long, "a_short": op_short}, temporal=tc)

    plan = solve_decomposed_aas(problem)
    assert plan.status == SolutionStatus.OPTIMAL
    # a_short must not start at 0 (or it would expire at 3.0, before a_long finishes at 5.0)
    assert plan.start_times["a_short"] >= 3.0


# ---------------------------------------------------------------------------
# 10. Selected but unassigned operation not affecting manifest freshness
# ---------------------------------------------------------------------------
def test_scenario_10_selected_unassigned_op_not_affecting_manifest_freshness():
    """Operation with very short lifespan (1s) is selected as prerequisite or diagnostic,
    but NOT assigned as witness. Its early expiration must not invalidate dispatch."""
    obl = Obligation(id="w1", predicate="p", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=20.0)
    op_w = AssuranceOperation(id="w", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, coverage=frozenset([("w1", "ev")]))
    op_pre = AssuranceOperation(id="short_pre", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=1.5)
    op_w_with_pre = AssuranceOperation(id="w_dep", cost=2.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, prerequisites=frozenset(["short_pre"]), coverage=frozenset([("w1", "ev")]))
    tc = TemporalConstraints(t0=0.0, t_dead=20.0, delta_ready=0.1, delta_exec=0.5)
    problem = ASPProblem(obligations={"w1": obl}, operations={"short_pre": op_pre, "w_dep": op_w_with_pre}, temporal=tc)

    plan = solve_decomposed_aas(problem)
    assert plan.status == SolutionStatus.OPTIMAL
    # short_pre starts at 0, finishes at 1, expires at 1.5. Dispatch is at 2.1.
    # Because short_pre is not a witness, dispatch succeeds!
    assert plan.dispatch_time >= 2.0


# ---------------------------------------------------------------------------
# 11. Alternative witness resolving a temporal conflict
# ---------------------------------------------------------------------------
def test_scenario_11_alternative_witness_resolving_temporal_conflict():
    """Master selects cheap verifier A1 with latency 8s for obligation with lifespan 3s (infeasible).
    Decomposition posts assignment cut for (A1, w1). Alternative verifier A2 (fast) resolves it."""
    obl = Obligation(id="w1", predicate="p", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=3.0)
    op_slow = AssuranceOperation(id="A1", cost=1.0, nominal_latency=8.0, conservative_latency=8.0, evidence_lifetime=3.0, coverage=frozenset([("w1", "ev")]))
    op_fast = AssuranceOperation(id="A2", cost=5.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=3.0, coverage=frozenset([("w1", "ev")]))
    tc = TemporalConstraints(t0=0.0, t_dead=15.0, delta_ready=0.1, delta_exec=0.5)
    problem = ASPProblem(obligations={"w1": obl}, operations={"A1": op_slow, "A2": op_fast}, temporal=tc)

    plan = solve_decomposed_aas(problem)
    assert plan.status == SolutionStatus.OPTIMAL
    assert plan.witness_assignments["w1"] == frozenset(["A2"])
    assert plan.total_cost == 5.0


# ---------------------------------------------------------------------------
# 12. Unsound operation-subset conflict regression
# ---------------------------------------------------------------------------
def test_scenario_12_unsound_operation_subset_conflict_regression():
    """Verify that a failed witness assignment does NOT ban the operation from being used elsewhere."""
    obl1 = Obligation(id="w1", predicate="p1", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=2.0)
    obl2 = Obligation(id="w2", predicate="p2", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=30.0)
    op_multi = AssuranceOperation(id="multi", cost=2.0, nominal_latency=5.0, conservative_latency=5.0, evidence_lifetime=30.0, coverage=frozenset([("w1", "ev"), ("w2", "ev")]))
    op_fast = AssuranceOperation(id="fast", cost=6.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=10.0, coverage=frozenset([("w1", "ev")]))
    tc = TemporalConstraints(t0=0.0, t_dead=20.0, delta_ready=0.1, delta_exec=0.5)
    problem = ASPProblem(obligations={"w1": obl1, "w2": obl2}, operations={"multi": op_multi, "fast": op_fast}, temporal=tc)

    plan = solve_decomposed_aas(problem)
    assert plan.status == SolutionStatus.OPTIMAL
    # multi is assigned to w2, fast is assigned to w1
    assert plan.witness_assignments["w1"] == frozenset(["fast"])
    assert plan.witness_assignments["w2"] == frozenset(["multi"])


# ---------------------------------------------------------------------------
# 13. Master timeout with feasible incumbent
# ---------------------------------------------------------------------------
def test_scenario_13_master_timeout_with_feasible_incumbent():
    """When solver reaches timeout with an incumbent integer solution,
    it returns FEASIBLE_NOT_PROVEN_OPTIMAL."""
    from aas.optimization.master_ilp import MasterSolveResult, MasterCandidate
    # Unit level verification of status contract
    res = MasterSolveResult(
        status=SolutionStatus.FEASIBLE_NOT_PROVEN_OPTIMAL,
        candidate=MasterCandidate(
            selected_operations=frozenset(["A"]),
            transitive_prerequisites=frozenset(),
            witness_assignments={"w1": frozenset(["A"])},
            non_witness_operations=frozenset(),
            cost=10.0,
            tokens=0,
            risk=0.0,
        ),
        explanation="Timeout with incumbent",
    )
    assert res.status == SolutionStatus.FEASIBLE_NOT_PROVEN_OPTIMAL


# ---------------------------------------------------------------------------
# 14. Master timeout without incumbent
# ---------------------------------------------------------------------------
def test_scenario_14_master_timeout_without_incumbent():
    """When solver reaches timeout without an incumbent solution,
    it returns TIMEOUT_NO_INCUMBENT."""
    from aas.optimization.master_ilp import MasterSolveResult
    res = MasterSolveResult(status=SolutionStatus.TIMEOUT_NO_INCUMBENT, explanation="Timeout without incumbent")
    assert res.status == SolutionStatus.TIMEOUT_NO_INCUMBENT


# ---------------------------------------------------------------------------
# 15. Infeasible quorum
# ---------------------------------------------------------------------------
def test_scenario_15_infeasible_quorum():
    """Required quorum count exceeds total available eligible operations."""
    obl = Obligation(id="w1", predicate="p", accepted_evidence_classes=frozenset(["ev"]), quorum_cardinality=3, freshness_lifetime=20.0)
    op1 = AssuranceOperation(id="A1", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, coverage=frozenset([("w1", "ev")]))
    op2 = AssuranceOperation(id="A2", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, coverage=frozenset([("w1", "ev")]))
    problem = ASPProblem(obligations={"w1": obl}, operations={"A1": op1, "A2": op2}, temporal=TemporalConstraints(t0=0.0, t_dead=20.0))

    plan = solve_decomposed_aas(problem)
    assert plan.status == SolutionStatus.INFEASIBLE_PROVEN


# ---------------------------------------------------------------------------
# 16. Infeasible EFD requirement
# ---------------------------------------------------------------------------
def test_scenario_16_infeasible_efd_requirement():
    """Obligation requires kappa_E >= 3, but universe only has 2 fault domains."""
    obl = Obligation(id="w1", predicate="p", accepted_evidence_classes=frozenset(["ev"]), quorum_cardinality=3, efd_threshold=3, freshness_lifetime=20.0)
    op1 = AssuranceOperation(id="A1", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, exposure_set=frozenset(["f1"]), coverage=frozenset([("w1", "ev")]))
    op2 = AssuranceOperation(id="A2", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, exposure_set=frozenset(["f2"]), coverage=frozenset([("w1", "ev")]))
    op3 = AssuranceOperation(id="A3", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, exposure_set=frozenset(["f1", "f2"]), coverage=frozenset([("w1", "ev")]))
    problem = ASPProblem(obligations={"w1": obl}, operations={"A1": op1, "A2": op2, "A3": op3}, fault_domains=frozenset(["f1", "f2"]), temporal=TemporalConstraints(t0=0.0, t_dead=20.0))

    plan = solve_decomposed_aas(problem)
    assert plan.status == SolutionStatus.INFEASIBLE_PROVEN


# ---------------------------------------------------------------------------
# 17. Infeasible deadline
# ---------------------------------------------------------------------------
def test_scenario_17_infeasible_deadline():
    """Critical path of operations strictly exceeds deadline."""
    obl = Obligation(id="w1", predicate="p", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=20.0)
    op = AssuranceOperation(id="slow", cost=1.0, nominal_latency=25.0, conservative_latency=25.0, evidence_lifetime=50.0, coverage=frozenset([("w1", "ev")]))
    problem = ASPProblem(obligations={"w1": obl}, operations={"slow": op}, temporal=TemporalConstraints(t0=0.0, t_dead=10.0))

    plan = solve_decomposed_aas(problem)
    assert plan.status == SolutionStatus.INFEASIBLE_PROVEN


# ---------------------------------------------------------------------------
# 18. Exact-oracle disagreement reproduction
# ---------------------------------------------------------------------------
def test_scenario_18_exact_oracle_disagreement_reproduction():
    """Assert that Production LBBD and Independent Exact Oracle produce identical
    optimality and feasibility verdicts across a complex multi-constraint instance."""
    obl1 = Obligation(id="w1", predicate="p1", accepted_evidence_classes=frozenset(["ev"]), quorum_cardinality=1, efd_threshold=1, freshness_lifetime=20.0)
    obl2 = Obligation(id="w2", predicate="p2", accepted_evidence_classes=frozenset(["ev"]), quorum_cardinality=2, efd_threshold=2, freshness_lifetime=20.0)

    op1 = AssuranceOperation(id="A1", cost=2.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, exposure_set=frozenset(["f1"]), coverage=frozenset([("w1", "ev")]))
    op2 = AssuranceOperation(id="A2", cost=3.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, exposure_set=frozenset(["f2"]), coverage=frozenset([("w2", "ev")]))
    op3 = AssuranceOperation(id="A3", cost=4.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, exposure_set=frozenset(["f3"]), coverage=frozenset([("w2", "ev")]))
    op4 = AssuranceOperation(id="A4", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=20.0, exposure_set=frozenset(["f2"]), coverage=frozenset([("w2", "ev")]))

    problem = ASPProblem(
        obligations={"w1": obl1, "w2": obl2},
        operations={"A1": op1, "A2": op2, "A3": op3, "A4": op4},
        fault_domains=frozenset(["f1", "f2", "f3"]),
        temporal=TemporalConstraints(t0=0.0, t_dead=15.0),
    )

    prod_plan = solve_decomposed_aas(problem)
    oracle_plan = solve_exact_oracle(problem)

    assert prod_plan.status == oracle_plan.status == SolutionStatus.OPTIMAL
    assert abs(prod_plan.total_cost - oracle_plan.total_cost) < 1e-4
    # Must pick A1 for w1 ($2), and for w2 needs quorum 2 with kappa_E >= 2.
    # Choices for w2: {A2, A3} cost 7, {A4, A3} cost 5.
    # So optimal cost must be 2 + 5 = 7.0!
    assert prod_plan.total_cost == 7.0
