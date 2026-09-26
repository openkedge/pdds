"""Common definitions, 24-domain fault topology, and workload sampling utilities."""
from __future__ import annotations
import numpy as np
from typing import NamedTuple
from pydantic import BaseModel, Field
from aas.model import ASPProblem, Obligation, AssuranceOperation, ResourceBudgets, TemporalConstraints

# Universe of 24 realistic distributed infrastructure fault domains
FAULT_DOMAINS = frozenset([
    # Network & DNS (4)
    "FD_NET_BACKBONE", "FD_DNS_PRIMARY", "FD_BGP_ROUTE", "FD_VPC_ROUTER",
    # Host & Hardware (4)
    "FD_HOST_IPMI", "FD_KERNEL_SUBSYS", "FD_HYPERVISOR", "FD_POWER_PDU",
    # Control Plane & Coordination (4)
    "FD_K8S_APISERVER", "FD_CONSUL_RAFT", "FD_ETCD_QUORUM", "FD_CLOUD_IAM_IDP",
    # Storage & CSI (4)
    "FD_STORAGE_SAN", "FD_EBS_CONTROL", "FD_S3_BACKUP", "FD_CSI_DRIVER",
    # Telemetry & Observability (4)
    "FD_PROMETHEUS_AGENT", "FD_LOG_SHIPPER", "FD_CLOUDWATCH", "FD_NODE_EXPORTER",
    # Security & Guardrails (4)
    "FD_KMS_HSM", "FD_SEC_GUARDRAIL", "FD_AUDIT_LOG", "FD_DUAL_AUTH_SERVICE"
])


class ScenarioInstance(BaseModel):
    scenario_id: str
    scenario_type: str
    instance_index: int
    seed: int
    problem: ASPProblem
    injected_fault_domains: list[str] = Field(default_factory=list)
    state_version: str = "v1"
    risk_escalation: bool = False
    new_obligations_on_escalation: list[Obligation] = Field(default_factory=list)


def sample_exposure_set(
    rng: np.random.Generator,
    preferred_domains: list[str],
    all_domains: list[str],
    min_domains: int = 1,
    max_domains: int = 3,
) -> frozenset[str]:
    """Sample 1 to 3 fault domains with bias toward preferred domain cluster."""
    k = rng.integers(min_domains, max_domains + 1)
    chosen = set()
    # High probability of picking from preferred domains
    if preferred_domains and rng.random() < 0.8:
        pref = rng.choice(preferred_domains)
        chosen.add(pref)
    while len(chosen) < k:
        c = rng.choice(all_domains)
        chosen.add(c)
    return frozenset(chosen)
