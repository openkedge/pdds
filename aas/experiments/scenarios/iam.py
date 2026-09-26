"""Cloud IAM / Network Boundary Reconfiguration Benchmark Scenario Generator."""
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


def generate_iam_instance(
    seed: int,
    instance_index: int = 0,
    kappa_E_target: int = 2,
    freshness_scale: float = 1.0,
    latency_scale: float = 1.0,
    inject_faults: bool = True,
) -> ScenarioInstance:
    """Generate a concrete Cloud IAM / Network Boundary assurance problem instance."""
    rng = np.random.default_rng(seed)
    domain_list = sorted(list(FAULT_DOMAINS))

    injected_fds = []
    if inject_faults and rng.random() < 0.15:
        n_inj = rng.integers(1, 4)
        injected_fds = list(rng.choice(domain_list, size=n_inj, replace=False))

    # 1. Obligations
    obls: dict[str, Obligation] = {
        "obl_cross_acct_auth": Obligation(
            id="obl_cross_acct_auth",
            predicate="trust_policy_evaluated == valid",
            accepted_evidence_classes=frozenset(["ev_auth"]),
            quorum_cardinality=2,
            efd_threshold=kappa_E_target,
            freshness_lifetime=15.0 * freshness_scale,
        ),
        "obl_netflow_sim": Obligation(
            id="obl_netflow_sim",
            predicate="vpc_reachability_isolated == true",
            accepted_evidence_classes=frozenset(["ev_netflow"]),
            quorum_cardinality=1,
            efd_threshold=1,
            freshness_lifetime=20.0 * freshness_scale,
        ),
        "obl_boundary_guardrail": Obligation(
            id="obl_boundary_guardrail",
            predicate="scp_boundary_satisfied == true",
            accepted_evidence_classes=frozenset(["ev_guardrail"]),
            quorum_cardinality=2,
            efd_threshold=kappa_E_target,
            freshness_lifetime=12.0 * freshness_scale,
        ),
        "obl_dual_control": Obligation(
            id="obl_dual_control",
            predicate="dual_control_token_signed == true",
            accepted_evidence_classes=frozenset(["ev_dual_ctrl"]),
            quorum_cardinality=1,
            efd_threshold=1,
            freshness_lifetime=8.0 * freshness_scale,
        ),
    }

    # 2. Operations
    ops: dict[str, AssuranceOperation] = {}

    # Cross-account authorization
    ops["op_iam_sim"] = AssuranceOperation(
        id="op_iam_sim",
        nominal_latency=0.5 * latency_scale,
        conservative_latency=0.7 * latency_scale,
        evidence_lifetime=15.0 * freshness_scale,
        cost=0.01,
        tokens=150,
        risk=0.01,
        exposure_set=frozenset(["FD_CLOUD_IAM_IDP", "FD_AUDIT_LOG"]),
        coverage=frozenset([("obl_cross_acct_auth", "ev_auth")]),
    )
    ops["op_trust_store_audit"] = AssuranceOperation(
        id="op_trust_store_audit",
        nominal_latency=1.0 * latency_scale,
        conservative_latency=1.3 * latency_scale,
        evidence_lifetime=15.0 * freshness_scale,
        cost=0.03,
        tokens=200,
        risk=0.01,
        exposure_set=frozenset(["FD_DUAL_AUTH_SERVICE", "FD_DNS_PRIMARY"]),
        coverage=frozenset([("obl_cross_acct_auth", "ev_auth")]),
    )
    ops["op_cached_policy_witness"] = AssuranceOperation(
        id="op_cached_policy_witness",
        nominal_latency=0.2 * latency_scale,
        conservative_latency=0.3 * latency_scale,
        evidence_lifetime=15.0 * freshness_scale,
        cost=0.005,
        tokens=50,
        risk=0.02,
        exposure_set=frozenset(["FD_CLOUD_IAM_IDP", "FD_AUDIT_LOG"]),  # Correlated with op_iam_sim!
        coverage=frozenset([("obl_cross_acct_auth", "ev_auth")]),
    )

    # Long-running network reachability analyzer (4.5 - 6.0s)
    sim_lat = float(rng.uniform(4.5, 5.5)) * latency_scale
    ops["op_reachability_analyzer"] = AssuranceOperation(
        id="op_reachability_analyzer",
        nominal_latency=sim_lat,
        conservative_latency=(sim_lat + 0.6),
        evidence_lifetime=20.0 * freshness_scale,
        cost=0.06,
        tokens=350,
        risk=0.03,
        exposure_set=frozenset(["FD_VPC_ROUTER", "FD_NET_BACKBONE"]),
        coverage=frozenset([("obl_netflow_sim", "ev_netflow")]),
    )

    # Security boundary guardrails
    ops["op_org_scp_eval"] = AssuranceOperation(
        id="op_org_scp_eval",
        nominal_latency=0.8 * latency_scale,
        conservative_latency=1.0 * latency_scale,
        evidence_lifetime=12.0 * freshness_scale,
        cost=0.02,
        tokens=180,
        risk=0.01,
        exposure_set=frozenset(["FD_SEC_GUARDRAIL", "FD_CLOUD_IAM_IDP"]),
        coverage=frozenset([("obl_boundary_guardrail", "ev_guardrail")]),
    )
    ops["op_local_sg_inspect"] = AssuranceOperation(
        id="op_local_sg_inspect",
        nominal_latency=0.7 * latency_scale,
        conservative_latency=0.9 * latency_scale,
        evidence_lifetime=12.0 * freshness_scale,
        cost=0.015,
        tokens=120,
        risk=0.01,
        exposure_set=frozenset(["FD_VPC_ROUTER", "FD_BGP_ROUTE"]),
        coverage=frozenset([("obl_boundary_guardrail", "ev_guardrail")]),
    )
    ops["op_kms_guardrail"] = AssuranceOperation(
        id="op_kms_guardrail",
        nominal_latency=1.6 * latency_scale,
        conservative_latency=2.0 * latency_scale,
        evidence_lifetime=12.0 * freshness_scale,
        cost=0.04,
        tokens=250,
        risk=0.01,
        exposure_set=frozenset(["FD_KMS_HSM", "FD_SEC_GUARDRAIL"]),
        coverage=frozenset([("obl_boundary_guardrail", "ev_guardrail")]),
    )

    # Dual control ephemeral signature
    ops["op_dual_control_token"] = AssuranceOperation(
        id="op_dual_control_token",
        nominal_latency=2.0 * latency_scale,
        conservative_latency=2.4 * latency_scale,
        evidence_lifetime=8.0 * freshness_scale,
        cost=0.05,
        tokens=300,
        risk=0.02,
        exposure_set=frozenset(["FD_KMS_HSM", "FD_DUAL_AUTH_SERVICE"]),
        coverage=frozenset([("obl_dual_control", "ev_dual_ctrl")]),
    )

    temporal = TemporalConstraints(
        t0=0.0,
        t_dead=22.0 * latency_scale,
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
        max_latency=22.0 * latency_scale,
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
        scenario_id=f"iam_{instance_index:04d}",
        scenario_type="CLOUD_IAM_BOUNDARY",
        instance_index=instance_index,
        seed=seed,
        problem=problem,
        injected_fault_domains=injected_fds,
    )
