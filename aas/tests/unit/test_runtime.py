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


def test_gateway_counts_distinct_witness_operations_and_decisive_cut():
    obl = Obligation(
        id="w", predicate="p", accepted_evidence_classes=frozenset({"ev"}),
        quorum_cardinality=2, efd_threshold=2, freshness_lifetime=10.0,
    )
    ops = {
        name: AssuranceOperation(
            id=name, cost=1.0, nominal_latency=1.0, conservative_latency=1.0,
            evidence_lifetime=10.0, exposure_set=frozenset({root}),
            coverage=frozenset({("w", "ev")}),
        ) for name, root in (("a", "f1"), ("b", "f2"), ("c", "f1"))
    }
    problem = ASPProblem(
        obligations={"w": obl}, operations=ops,
        fault_domains=frozenset({"f1", "f2"}), temporal=TemporalConstraints(t_dead=10.0),
    )
    def receipt(name: str, suffix: str, extra_roots: frozenset[str] = frozenset()) -> EvidenceReceipt:
        return EvidenceReceipt(
            receipt_id=name + suffix, operation_id=name, evidence_class="ev",
            observation_time=0.0, emission_time=1.0, lifespan=10.0,
            exposure_set=extra_roots,
        )
    gateway = CACAdmissionGateway(problem)
    duplicate = gateway.evaluate_manifest({"w": [receipt("a", "1"), receipt("a", "2")]}, 1.0)
    assert not duplicate.quorum_valid
    correlated_extra = gateway.evaluate_manifest(
        {"w": [receipt("a", "1"), receipt("b", "1"), receipt("c", "1")]}, 1.0,
    )
    assert not correlated_extra.efd_valid
    discovered_root = gateway.evaluate_manifest(
        {"w": [receipt("a", "1"), receipt("b", "1", frozenset({"f1"}))]}, 1.0,
    )
    assert not discovered_root.efd_valid


def test_runtime_preserves_uncertified_initial_plan_status():
    obl = Obligation(id="w", predicate="p", accepted_evidence_classes=frozenset(["ev"]), freshness_lifetime=10.0)
    op = AssuranceOperation(id="a", cost=1.0, nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=10.0, coverage=frozenset([("w", "ev")]))
    problem = ASPProblem(obligations={"w": obl}, operations={"a": op}, temporal=TemporalConstraints(t0=0.0, t_dead=10.0))
    executor = AdaptiveRuntimeExecutor(problem, VirtualExecutionBackend(seed=1), CACAdmissionGateway(problem))

    status, decision, plan = executor.run(initial_plan=Plan(status=SolutionStatus.INDETERMINATE))

    assert status == SolutionStatus.INDETERMINATE
    assert decision is None
    assert plan.status == SolutionStatus.INDETERMINATE


def test_timeout_repair_reuses_completed_receipt_and_static_control_stops():
    obligations = {
        name: Obligation(id=name, predicate=name, accepted_evidence_classes=frozenset({"ev"}), freshness_lifetime=100.0)
        for name in ("a", "b")
    }
    operations = {
        name: AssuranceOperation(
            id=name, cost=cost, nominal_latency=latency, conservative_latency=latency,
            evidence_lifetime=100.0, coverage=frozenset({(claim, "ev")}),
        )
        for name, cost, latency, claim in (
            ("a", 1.0, 1.0, "a"), ("bcheap", 1.0, 3.0, "b"), ("balt", 2.0, 1.0, "b")
        )
    }
    problem = ASPProblem(
        obligations=obligations, operations=operations,
        temporal=TemporalConstraints(t_dead=20.0),
    )
    outcomes = {}
    for mode in ("reuse", "no_reuse", "resynthesis", "static"):
        backend = VirtualExecutionBackend(seed=2, lognormal_sigma=0.0)
        backend.injected_timeouts.add("bcheap")
        executor = AdaptiveRuntimeExecutor(
            problem, backend, CACAdmissionGateway(problem),
            enable_repair=mode != "static",
            enable_incremental_repair=mode != "resynthesis",
            enable_receipt_reuse=mode == "reuse",
        )
        status, decision, _ = executor.run()
        outcomes[mode] = (status, decision, executor)

    assert outcomes["reuse"][1].is_admitted
    assert outcomes["no_reuse"][1].is_admitted
    assert outcomes["resynthesis"][1].is_admitted
    assert outcomes["static"][1] is None
    assert outcomes["static"][2].repair_count == 0
    assert outcomes["reuse"][2].reused_receipts_count == 1
    assert outcomes["reuse"][2].ledger.cost_commit == 4.0
    assert outcomes["no_reuse"][2].ledger.cost_commit == 5.0
    assert outcomes["resynthesis"][2].ledger.cost_commit == 5.0
    launches = [r.time_point for r in outcomes["reuse"][2].trace if r.event_type == "OPERATION_LAUNCHED"]
    assert 2.0 in launches  # Scheduled start is honored before the timeout event.
