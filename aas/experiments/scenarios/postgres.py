"""PostgreSQL Failover Benchmark Scenario Generator."""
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


def generate_postgres_instance(
    seed: int,
    instance_index: int = 0,
    kappa_E_target: int = 2,
    freshness_scale: float = 1.0,
    latency_scale: float = 1.0,
    inject_faults: bool = True,
) -> ScenarioInstance:
    """Generate a concrete PostgreSQL failover assurance problem instance."""
    rng = np.random.default_rng(seed)
    domain_list = sorted(list(FAULT_DOMAINS))

    injected_fds = []
    if inject_faults and rng.random() < 0.15:
        n_inj = rng.integers(1, 4)
        injected_fds = list(rng.choice(domain_list, size=n_inj, replace=False))

    # 1. Obligations
    obls: dict[str, Obligation] = {
        "obl_topology": Obligation(
            id="obl_topology",
            predicate="cluster_topology_consistent == true",
            accepted_evidence_classes=frozenset(["ev_topology"]),
            quorum_cardinality=1,
            efd_threshold=1,
            freshness_lifetime=30.0 * freshness_scale,
        ),
        "obl_rep_lag": Obligation(
            id="obl_rep_lag",
            predicate="replication_lag_bytes <= 1048576",
            accepted_evidence_classes=frozenset(["ev_rep_lag"]),
            quorum_cardinality=2,
            efd_threshold=kappa_E_target,
            freshness_lifetime=5.0 * freshness_scale,  # tight freshness lifetime!
        ),
        "obl_fencing": Obligation(
            id="obl_fencing",
            predicate="primary_fenced == true",
            accepted_evidence_classes=frozenset(["ev_fencing"]),
            quorum_cardinality=1,
            efd_threshold=1,
            freshness_lifetime=10.0 * freshness_scale,
        ),
        "obl_pitr_dryrun": Obligation(
            id="obl_pitr_dryrun",
            predicate="pitr_recovery_clean == true",
            accepted_evidence_classes=frozenset(["ev_pitr"]),
            quorum_cardinality=1,
            efd_threshold=1,
            freshness_lifetime=20.0 * freshness_scale,
        ),
    }

    # 2. Operations
    ops: dict[str, AssuranceOperation] = {}

    # Topology verifiers
    ops["op_consul_topology"] = AssuranceOperation(
        id="op_consul_topology",
        nominal_latency=0.3 * latency_scale,
        conservative_latency=0.4 * latency_scale,
        evidence_lifetime=30.0 * freshness_scale,
        cost=0.01,
        tokens=100,
        risk=0.01,
        exposure_set=frozenset(["FD_CONSUL_RAFT", "FD_NET_BACKBONE"]),
        coverage=frozenset([("obl_topology", "ev_topology")]),
    )
    ops["op_pg_control_topology"] = AssuranceOperation(
        id="op_pg_control_topology",
        nominal_latency=0.5 * latency_scale,
        conservative_latency=0.7 * latency_scale,
        evidence_lifetime=30.0 * freshness_scale,
        cost=0.02,
        tokens=150,
        risk=0.02,
        exposure_set=frozenset(["FD_HOST_IPMI", "FD_KERNEL_SUBSYS"]),
        coverage=frozenset([("obl_topology", "ev_topology")]),
    )

    # Replication lag verifiers
    # Cheap verifiers share node_exporter and log_shipper!
    ops["op_rep_lag_replica1"] = AssuranceOperation(
        id="op_rep_lag_replica1",
        nominal_latency=0.3 * latency_scale,
        conservative_latency=0.4 * latency_scale,
        evidence_lifetime=5.0 * freshness_scale,
        cost=0.01,
        tokens=100,
        risk=0.01,
        exposure_set=frozenset(["FD_PROMETHEUS_AGENT", "FD_NODE_EXPORTER"]),
        coverage=frozenset([("obl_rep_lag", "ev_rep_lag")]),
    )
    ops["op_rep_lag_replica2"] = AssuranceOperation(
        id="op_rep_lag_replica2",
        nominal_latency=0.4 * latency_scale,
        conservative_latency=0.5 * latency_scale,
        evidence_lifetime=5.0 * freshness_scale,
        cost=0.01,
        tokens=100,
        risk=0.01,
        exposure_set=frozenset(["FD_PROMETHEUS_AGENT", "FD_NODE_EXPORTER"]),  # Shared FD with replica1!
        coverage=frozenset([("obl_rep_lag", "ev_rep_lag")]),
    )
    ops["op_rep_lag_external"] = AssuranceOperation(
        id="op_rep_lag_external",
        nominal_latency=1.2 * latency_scale,
        conservative_latency=1.5 * latency_scale,
        evidence_lifetime=6.0 * freshness_scale,
        cost=0.04,
        tokens=250,
        risk=0.01,
        exposure_set=frozenset(["FD_CLOUDWATCH", "FD_VPC_ROUTER"]),  # Independent FD
        coverage=frozenset([("obl_rep_lag", "ev_rep_lag")]),
    )
    ops["op_rep_lag_direct_sql"] = AssuranceOperation(
        id="op_rep_lag_direct_sql",
        nominal_latency=0.8 * latency_scale,
        conservative_latency=1.0 * latency_scale,
        evidence_lifetime=6.0 * freshness_scale,
        cost=0.03,
        tokens=200,
        risk=0.02,
        exposure_set=frozenset(["FD_STORAGE_SAN", "FD_ETCD_QUORUM"]),
        coverage=frozenset([("obl_rep_lag", "ev_rep_lag")]),
    )

    # Primary fencing (Long-running: 4.0 - 6.0s)
    fencing_lat = float(rng.uniform(4.0, 5.5)) * latency_scale
    ops["op_fence_ipmi"] = AssuranceOperation(
        id="op_fence_ipmi",
        nominal_latency=fencing_lat,
        conservative_latency=(fencing_lat + 0.5),
        evidence_lifetime=10.0 * freshness_scale,
        cost=0.05,
        tokens=300,
        risk=0.05,
        exposure_set=frozenset(["FD_HOST_IPMI", "FD_POWER_PDU"]),
        coverage=frozenset([("obl_fencing", "ev_fencing")]),
    )
    ops["op_fence_san"] = AssuranceOperation(
        id="op_fence_san",
        nominal_latency=(fencing_lat + 0.3),
        conservative_latency=(fencing_lat + 0.8),
        evidence_lifetime=10.0 * freshness_scale,
        cost=0.08,
        tokens=400,
        risk=0.03,
        exposure_set=frozenset(["FD_STORAGE_SAN", "FD_KERNEL_SUBSYS"]),
        coverage=frozenset([("obl_fencing", "ev_fencing")]),
    )

    # Rollback / PITR dryrun with prerequisite
    ops["op_verify_wal_archive"] = AssuranceOperation(
        id="op_verify_wal_archive",
        nominal_latency=1.5 * latency_scale,
        conservative_latency=1.8 * latency_scale,
        evidence_lifetime=25.0 * freshness_scale,
        cost=0.02,
        tokens=150,
        risk=0.01,
        exposure_set=frozenset(["FD_S3_BACKUP", "FD_NET_BACKBONE"]),
    )
    ops["op_dryrun_pitr"] = AssuranceOperation(
        id="op_dryrun_pitr",
        nominal_latency=2.5 * latency_scale,
        conservative_latency=3.0 * latency_scale,
        evidence_lifetime=20.0 * freshness_scale,
        cost=0.05,
        tokens=350,
        risk=0.04,
        exposure_set=frozenset(["FD_HYPERVISOR", "FD_S3_BACKUP"]),
        prerequisites=frozenset(["op_verify_wal_archive"]),
        coverage=frozenset([("obl_pitr_dryrun", "ev_pitr")]),
    )

    temporal = TemporalConstraints(
        t0=0.0,
        t_dead=25.0 * latency_scale,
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
        max_latency=25.0 * latency_scale,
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
        scenario_id=f"postgres_{instance_index:04d}",
        scenario_type="POSTGRESQL_FAILOVER",
        instance_index=instance_index,
        seed=seed,
        problem=problem,
        injected_fault_domains=injected_fds,
    )
