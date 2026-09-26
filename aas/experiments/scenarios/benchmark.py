"""Benchmark Scenario Registry and Workload Generator."""
from __future__ import annotations
from typing import Sequence
from experiments.scenarios.common import ScenarioInstance
from experiments.scenarios.postgres import generate_postgres_instance
from experiments.scenarios.kubernetes import generate_kubernetes_instance
from experiments.scenarios.iam import generate_iam_instance


def generate_benchmark_instance(
    scenario_type: str,
    seed: int,
    instance_index: int = 0,
    kappa_E_target: int = 2,
    freshness_scale: float = 1.0,
    latency_scale: float = 1.0,
    inject_faults: bool = True,
) -> ScenarioInstance:
    """Factory to generate scenario instances by scenario type."""
    s_type = scenario_type.lower()
    if "postgres" in s_type:
        return generate_postgres_instance(
            seed=seed,
            instance_index=instance_index,
            kappa_E_target=kappa_E_target,
            freshness_scale=freshness_scale,
            latency_scale=latency_scale,
            inject_faults=inject_faults,
        )
    elif "k8s" in s_type or "kubernetes" in s_type:
        return generate_kubernetes_instance(
            seed=seed,
            instance_index=instance_index,
            kappa_E_target=kappa_E_target,
            freshness_scale=freshness_scale,
            latency_scale=latency_scale,
            inject_faults=inject_faults,
        )
    elif "iam" in s_type or "cloud" in s_type:
        return generate_iam_instance(
            seed=seed,
            instance_index=instance_index,
            kappa_E_target=kappa_E_target,
            freshness_scale=freshness_scale,
            latency_scale=latency_scale,
            inject_faults=inject_faults,
        )
    else:
        raise ValueError(f"Unknown scenario type: {scenario_type}")


def generate_full_workload_suite(
    total_instances: int = 1200,
    base_seed: int = 1000,
) -> list[ScenarioInstance]:
    """Generate the complete manuscript benchmark workload:
    - total_instances uniformly partitioned across 3 scenarios (e.g. 400 each for 1200 total).
    - Deterministic seeds: base_seed .. base_seed + total_instances - 1.
    """
    instances_per_scenario = total_instances // 3
    workload: list[ScenarioInstance] = []

    for i in range(instances_per_scenario):
        seed = base_seed + i
        workload.append(generate_postgres_instance(seed=seed, instance_index=i))

    for i in range(instances_per_scenario):
        seed = base_seed + instances_per_scenario + i
        workload.append(generate_kubernetes_instance(seed=seed, instance_index=i))

    for i in range(instances_per_scenario):
        seed = base_seed + 2 * instances_per_scenario + i
        workload.append(generate_iam_instance(seed=seed, instance_index=i))

    return workload
