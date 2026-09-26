"""Unit tests for typed ASP models."""
import pytest
from pydantic import ValidationError
from aas.model import (
    Obligation,
    AssuranceOperation,
    ASPProblem,
    ResourceBudgets,
    TemporalConstraints,
    MalformedASPError,
    DependencyCycleError,
)


def test_obligation_validation():
    obl = Obligation(
        id="obl_topo",
        predicate="cluster_topology_consistent",
        accepted_evidence_classes=frozenset(["telemetry", "attestation"]),
        quorum_cardinality=2,
        efd_threshold=2,
        freshness_lifetime=30.0,
    )
    assert obl.id == "obl_topo"
    assert obl.quorum.cardinality == 2
    assert obl.efd_threshold == 2


def test_operation_latency_validation():
    # Valid operation
    op = AssuranceOperation(
        id="op_1",
        nominal_latency=1.0,
        conservative_latency=1.5,
        evidence_lifetime=10.0,
        coverage=frozenset([("obl_topo", "telemetry")]),
    )
    assert op.conservative_latency == 1.5

    # Conservative < Nominal must raise ValidationError
    with pytest.raises(ValidationError):
        AssuranceOperation(
            id="op_invalid",
            nominal_latency=2.0,
            conservative_latency=1.0,
            evidence_lifetime=10.0,
        )


def test_dependency_cycle_detection():
    # A -> B -> C -> A
    op_a = AssuranceOperation(id="A", nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=5.0, prerequisites=frozenset(["C"]))
    op_b = AssuranceOperation(id="B", nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=5.0, prerequisites=frozenset(["A"]))
    op_c = AssuranceOperation(id="C", nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=5.0, prerequisites=frozenset(["B"]))
    obl = Obligation(id="w1", predicate="p", accepted_evidence_classes=frozenset(["e"]), freshness_lifetime=10.0)
    tc = TemporalConstraints(t0=0.0, t_dead=20.0)

    problem = ASPProblem(
        obligations={"w1": obl},
        operations={"A": op_a, "B": op_b, "C": op_c},
        temporal=tc,
    )
    with pytest.raises(DependencyCycleError):
        problem.validate_well_formedness()


def test_missing_prerequisite_detection():
    op_a = AssuranceOperation(id="A", nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=5.0, prerequisites=frozenset(["MISSING"]))
    obl = Obligation(id="w1", predicate="p", accepted_evidence_classes=frozenset(["e"]), freshness_lifetime=10.0)
    tc = TemporalConstraints(t0=0.0, t_dead=20.0)

    problem = ASPProblem(
        obligations={"w1": obl},
        operations={"A": op_a},
        temporal=tc,
    )
    with pytest.raises(MalformedASPError):
        problem.validate_well_formedness()


def test_transitive_prerequisite_closure():
    # D -> C -> B -> A
    op_d = AssuranceOperation(id="D", nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=5.0)
    op_c = AssuranceOperation(id="C", nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=5.0, prerequisites=frozenset(["D"]))
    op_b = AssuranceOperation(id="B", nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=5.0, prerequisites=frozenset(["C"]))
    op_a = AssuranceOperation(id="A", nominal_latency=1.0, conservative_latency=1.0, evidence_lifetime=5.0, prerequisites=frozenset(["B"]))
    obl = Obligation(id="w1", predicate="p", accepted_evidence_classes=frozenset(["e"]), freshness_lifetime=10.0)
    tc = TemporalConstraints(t0=0.0, t_dead=20.0)

    problem = ASPProblem(
        obligations={"w1": obl},
        operations={"A": op_a, "B": op_b, "C": op_c, "D": op_d},
        temporal=tc,
    )
    closure = problem.get_prerequisite_closure(["A"])
    assert closure == frozenset(["A", "B", "C", "D"])
