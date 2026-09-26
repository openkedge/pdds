"""Kubernetes Node Remediation Benchmark Scenario Generator."""
from __future__ import annotations
import numpy as np
from aas.model import (
    ASPProblem,
    Obligation,
    AssuranceOperation,
    ResourceBudgets,
    TemporalConstraints,
)
from experiments.scenarios.common import FAULT_DOMAINS, ScenarioInstance


def generate_kubernetes_instance(
    seed: int,
    instance_index: int = 0,
    kappa_E_target: int = 2,
    freshness_scale: float = 1.0,
    latency_scale: float = 1.0,
    inject_faults: bool = True,
) -> ScenarioInstance:
    """Generate a concrete Kubernetes node drain assurance problem instance."""
    rng = np.random.default_rng(seed)
    domain_list = sorted(list(FAULT_DOMAINS))

    injected_fds = []
    if inject_faults and rng.random() < 0.15:
        n_inj = rng.integers(1, 4)
        injected_fds = list(rng.choice(domain_list, size=n_inj, replace=False))

    # 1. Obligations
    obls: dict[str, Obligation] = {
        "obl_node_health": Obligation(
            id="obl_node_health",
            predicate="node_ready_condition == false_unrecoverable",
            accepted_evidence_classes=frozenset(["ev_node_health"]),
            quorum_cardinality=2,
            efd_threshold=kappa_E_target,
            freshness_lifetime=10.0 * freshness_scale,
        ),
        "obl_pdb_headroom": Obligation(
            id="obl_pdb_headroom",
            predicate="eviction_disruption_budget >= 1",
            accepted_evidence_classes=frozenset(["ev_pdb"]),
            quorum_cardinality=1,
            efd_threshold=1,
            freshness_lifetime=15.0 * freshness_scale,
        ),
        "obl_pv_detach": Obligation(
            id="obl_pv_detach",
            predicate="volume_attachments_drainable == true",
            accepted_evidence_classes=frozenset(["ev_pv_detach"]),
            quorum_cardinality=2,
            efd_threshold=kappa_E_target,
            freshness_lifetime=12.0 * freshness_scale,
        ),
        "obl_ingress_redirect": Obligation(
            id="obl_ingress_redirect",
            predicate="traffic_weight_drained_node == 0",
            accepted_evidence_classes=frozenset(["ev_ingress"]),
            quorum_cardinality=1,
            efd_threshold=1,
            freshness_lifetime=8.0 * freshness_scale,
        ),
    }

    # 2. Operations
    ops: dict[str, AssuranceOperation] = {}

    # Node health witnesses: Kubelet vs Kernel vs IPMI
    ops["op_kubelet_health"] = AssuranceOperation(
        id="op_kubelet_health",
        nominal_latency=0.4 * latency_scale,
        conservative_latency=0.5 * latency_scale,
        evidence_lifetime=10.0 * freshness_scale,
        cost=0.01,
        tokens=100,
        risk=0.01,
        exposure_set=frozenset(["FD_K8S_APISERVER", "FD_NODE_EXPORTER"]),
        coverage=frozenset([("obl_node_health", "ev_node_health")]),
    )
    ops["op_kernel_syslog"] = AssuranceOperation(
        id="op_kernel_syslog",
        nominal_latency=0.6 * latency_scale,
        conservative_latency=0.8 * latency_scale,
        evidence_lifetime=10.0 * freshness_scale,
        cost=0.01,
        tokens=120,
        risk=0.01,
        exposure_set=frozenset(["FD_KERNEL_SUBSYS", "FD_LOG_SHIPPER"]),
        coverage=frozenset([("obl_node_health", "ev_node_health")]),
    )
    ops["op_bmc_health"] = AssuranceOperation(
        id="op_bmc_health",
        nominal_latency=2.2 * latency_scale,
        conservative_latency=2.6 * latency_scale,
        evidence_lifetime=12.0 * freshness_scale,
        cost=0.04,
        tokens=200,
        risk=0.02,
        exposure_set=frozenset(["FD_HOST_IPMI", "FD_POWER_PDU"]),
        coverage=frozenset([("obl_node_health", "ev_node_health")]),
    )

    # PDB headroom check
    ops["op_pdb_api_check"] = AssuranceOperation(
        id="op_pdb_api_check",
        nominal_latency=0.8 * latency_scale,
        conservative_latency=1.0 * latency_scale,
        evidence_lifetime=15.0 * freshness_scale,
        cost=0.02,
        tokens=150,
        risk=0.01,
        exposure_set=frozenset(["FD_K8S_APISERVER", "FD_ETCD_QUORUM"]),
        coverage=frozenset([("obl_pdb_headroom", "ev_pdb")]),
    )

    # Persistent Volume Detach checks
    ops["op_csi_volume_status"] = AssuranceOperation(
        id="op_csi_volume_status",
        nominal_latency=1.8 * latency_scale,
        conservative_latency=2.2 * latency_scale,
        evidence_lifetime=12.0 * freshness_scale,
        cost=0.02,
        tokens=180,
        risk=0.01,
        exposure_set=frozenset(["FD_CSI_DRIVER", "FD_K8S_APISERVER"]),
        coverage=frozenset([("obl_pv_detach", "ev_pv_detach")]),
    )
    ops["op_ebs_volume_status"] = AssuranceOperation(
        id="op_ebs_volume_status",
        nominal_latency=1.5 * latency_scale,
        conservative_latency=1.9 * latency_scale,
        evidence_lifetime=12.0 * freshness_scale,
        cost=0.03,
        tokens=200,
        risk=0.01,
        exposure_set=frozenset(["FD_EBS_CONTROL", "FD_VPC_ROUTER"]),
        coverage=frozenset([("obl_pv_detach", "ev_pv_detach")]),
    )
    ops["op_storage_san_status"] = AssuranceOperation(
        id="op_storage_san_status",
        nominal_latency=3.5 * latency_scale,
        conservative_latency=4.0 * latency_scale,
        evidence_lifetime=14.0 * freshness_scale,
        cost=0.06,
        tokens=300,
        risk=0.02,
        exposure_set=frozenset(["FD_STORAGE_SAN", "FD_NET_BACKBONE"]),
        coverage=frozenset([("obl_pv_detach", "ev_pv_detach")]),
    )

    # Ingress route redirection
    ops["op_ingress_sync"] = AssuranceOperation(
        id="op_ingress_sync",
        nominal_latency=0.9 * latency_scale,
        conservative_latency=1.1 * latency_scale,
        evidence_lifetime=8.0 * freshness_scale,
        cost=0.02,
        tokens=100,
        risk=0.01,
        exposure_set=frozenset(["FD_BGP_ROUTE", "FD_K8S_APISERVER"]),
        coverage=frozenset([("obl_ingress_redirect", "ev_ingress")]),
    )

    temporal = TemporalConstraints(
        t0=0.0,
        t_dead=20.0 * latency_scale,
        delta_exec=0.5,
        delta_disp=0.1,
        delta_verify=0.05,
        delta_mint=0.05,
        epsilon_skew=0.02,
        epsilon_guard=0.1,
        grid_step=0.2,
    )

    budgets = ResourceBudgets(
        cost_budget=1.00,
        max_latency=20.0 * latency_scale,
        token_budget=100000,
        risk_budget=1.00,
        k_max=4,
    )

    problem = ASPProblem(
        obligations=obls,
        operations=ops,
        fault_domains=FAULT_DOMAINS,
        budgets=budgets,
        temporal=temporal,
    )

    return ScenarioInstance(
        scenario_id=f"k8s_{instance_index:04d}",
        scenario_type="KUBERNETES_NODE_DRAIN",
        instance_index=instance_index,
        seed=seed,
        problem=problem,
        injected_fault_domains=injected_fds,
    )
