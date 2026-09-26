"""Paired freshness and diversity sweeps with operation-keyed latency draws."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from pathlib import Path

from experiments.accounting import EvaluationMode
from experiments.baselines.policy_runner import run_trial
from experiments.scenarios.benchmark import generate_benchmark_instance


def latency_draws(problem, seed: int) -> dict[str, float]:
    """Draw once per operation, independent of policy launch order."""
    draws = {}
    for op_id, op in problem.operations.items():
        keyed_seed = int.from_bytes(hashlib.sha256(f"{seed}:{op_id}".encode()).digest()[:8], "big")
        draws[op_id] = random.Random(keyed_seed).lognormvariate(math.log(op.nominal_latency), 0.35)
    return draws


def run_study(instances_per_study: int = 30) -> list[dict[str, object]]:
    rows = []
    experiments = (
        ("freshness", (0.6, 1.0, 1.5), ("B5_CONSTRAINT_FORWARD", "B4_FULL_AAS")),
        ("diversity", (1, 2, 3), ("B2_GREEDY_PORTFOLIO", "B4_FULL_AAS")),
    )
    for study, parameters, policies in experiments:
        for index in range(instances_per_study):
            scenario = "postgres" if study == "freshness" else ("postgres", "kubernetes", "iam")[index % 3]
            seed = (7000 if study == "freshness" else 8000) + index
            reference = generate_benchmark_instance(
                scenario, seed, index, inject_faults=(study == "diversity"),
            )
            draws = latency_draws(reference.problem, seed)
            draw_hash = hashlib.sha256(json.dumps(draws, sort_keys=True).encode()).hexdigest()[:16]
            for parameter in parameters:
                instance = generate_benchmark_instance(
                    scenario, seed, index,
                    freshness_scale=float(parameter) if study == "freshness" else 1.0,
                    kappa_E_target=int(parameter) if study == "diversity" else 2,
                    inject_faults=(study == "diversity"),
                )
                assert set(instance.problem.operations) == set(reference.problem.operations)
                assert instance.injected_fault_domains == reference.injected_fault_domains
                for policy in policies:
                    outcome = run_trial(
                        instance, policy, EvaluationMode.MODE_A_RETROSPECTIVE,
                        experiment_id=f"paired_{study}", latency_draws=draws,
                    )
                    rows.append({
                        "study": study, "base_id": f"{scenario}:{seed}",
                        "seed": seed, "scenario": scenario, "parameter": parameter,
                        "policy": policy, "admitted": outcome.is_admitted,
                        "category": outcome.primary_category.value,
                        "attempted_cost": outcome.total_cost,
                        "execution_latency": outcome.execution_latency,
                        "fault_domains": json.dumps(instance.injected_fault_domains),
                        "latency_draw_hash": draw_hash,
                    })
    return rows


if __name__ == "__main__":
    rows = run_study()
    path = Path(__file__).parent / "results" / "raw" / "paired_sensitivity.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} paired sensitivity records to {path}")
