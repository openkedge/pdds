"""Unit tests for Phase 2 Runtime components."""
import pytest
from aas.model import (
    Obligation,
    AssuranceOperation,
    ASPProblem,
    TemporalConstraints,
    ResourceBudgets,
    SolutionStatus,
    Plan,
)
from aas.runtime import (
    ResourceLedger,
    VirtualExecutionBackend,
    EvidenceReceipt,
    CACAdmissionGateway,
    ConsequentialDiagnosticEngine,
    AdaptiveRuntimeExecutor,
)


def test_resource_ledger_invariants():
    ledger = ResourceLedger(total_cost=100.0, total_tokens=1000, total_risk=5.0)
    assert ledger.can_reserve(40.0, 400, 2.0)
    assert ledger.reserve(40.0, 400, 2.0)
    assert ledger.cost_rem == 60.0
    assert ledger.cost_resv == 40.0

    ledger.commit(40.0, 400, 2.0)
    assert ledger.cost_resv == 0.0
    assert ledger.cost_commit == 40.0
    ledger.assert_invariants()


def test_consequential_risk_stratification():
    engine = ConsequentialDiagnosticEngine(max_recursion_depth=3)
    # Valid descending risk: q (risk 2.0) -> diag1 (risk 1.0) -> diag2 (risk 0.5)
    diag1 = AssuranceOperation(id="d1", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=10.0, risk=1.0)
    diag2 = AssuranceOperation(id="d2", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=10.0, risk=0.5)

    subplans = {"q": [diag1], "d1": [diag2]}
    risks = {"q": 2.0, "d1": 1.0, "d2": 0.5}

    verdict = engine.evaluate_diagnostic_tree("q", 2.0, subplans, risks)
    assert verdict.is_admissible
    assert verdict.is_stratified
    assert verdict.max_depth == 2

    # Inadmissible: non-descending risk
    risks_bad = {"q": 2.0, "d1": 2.5}
    subplans_bad = {"q": [diag1]}
    verdict_bad = engine.evaluate_diagnostic_tree("q", 2.0, subplans_bad, risks_bad)
    assert not verdict_bad.is_admissible
    assert not verdict_bad.is_stratified


def test_consequential_cycle_detection():
    engine = ConsequentialDiagnosticEngine(max_recursion_depth=4)
    # Cycle: a1 -> a2 -> a1
    op1 = AssuranceOperation(id="a1", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=10.0, risk=0.5)
    op2 = AssuranceOperation(id="a2", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=10.0, risk=0.5)

    subplans = {"a1": [op2], "a2": [op1]}
    risks = {"a1": 1.0, "a2": 0.8}
    verdict = engine.evaluate_diagnostic_tree("a1", 1.0, subplans, risks)
    assert not verdict.is_admissible
    assert verdict.contains_cycle


def test_adaptive_runtime_execution_and_gateway():
    obl = Obligation(id="w1", predicate="p", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=10.0)
    op = AssuranceOperation(id="A", cost=2.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=10.0, coverage=frozenset([("w1", "ev")]))
    tc = TemporalConstraints(t0=0.0, t_dead=10.0)
    problem = ASPProblem(obligations={"w1": obl}, operations={"A": op}, temporal=tc)

    backend = VirtualExecutionBackend(seed=123)
    gateway = CACAdmissionGateway(problem)
    executor = AdaptiveRuntimeExecutor(problem, backend, gateway)

    status, decision, plan = executor.run()
    assert status == SolutionStatus.OPTIMAL
    assert decision.is_admitted
    assert plan.total_cost == 2.0


def test_runtime_preserves_uncertified_initial_plan_status():
    obl = Obligation(id="w", predicate="p", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=10.0)
    op = AssuranceOperation(id="a", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=10.0, coverage=frozenset([("w", "ev")]))
    problem = ASPProblem(obligations={"w": obl}, operations={"a": op}, temporal=TemporalConstraints(t0=0.0, t_dead=10.0))
    executor = AdaptiveRuntimeExecutor(problem, VirtualExecutionBackend(seed=1), CACAdmissionGateway(problem))

    status, decision, plan = executor.run(initial_plan=Plan(status=SolutionStatus.INDETERMINATE))

    assert status == SolutionStatus.INDETERMINATE
    assert decision is None
    assert plan.status == SolutionStatus.INDETERMINATE
