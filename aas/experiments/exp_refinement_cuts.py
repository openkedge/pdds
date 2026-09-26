"""Matched small instances that require certified decomposition refinement."""
from __future__ import annotations

import csv
import random
from pathlib import Path

from aas.model import ASPProblem, AssuranceOperation, Obligation, TemporalConstraints
from aas.optimization.decomposition import solve_decomposed_aas
from aas.optimization.exact_oracle import solve_exact_oracle
from aas.optimization.master_ilp import MasterILPSolver
from aas.temporal.authoritative_solver import solve_authoritative_temporal


def make_case(kind: str, seed: int) -> ASPProblem:
    rng = random.Random(seed)
    obligation = Obligation(
        id="w", predicate="safe", accepted_evidence_classes=frozenset({"ev"}),
        freshness_lifetime=12.0,
    )
    if kind == "lifetime":
        cheap = AssuranceOperation(
            id="cheap", cost=1.0, nominal_latency=2.0, conservative_latency=2.0,
            evidence_lifetime=rng.uniform(0.6, 1.6), coverage=frozenset({("w", "ev")}),
        )
        operations = {cheap.id: cheap}
        deadline = 10.0
    elif kind == "precedence":
        prerequisite = AssuranceOperation(
            id="pre", cost=0.5, nominal_latency=2.0, conservative_latency=2.0,
            evidence_lifetime=12.0,
        )
        cheap = AssuranceOperation(
            id="cheap", cost=0.5, nominal_latency=2.0, conservative_latency=2.0,
            evidence_lifetime=12.0, prerequisites=frozenset({"pre"}),
            coverage=frozenset({("w", "ev")}),
        )
        operations = {prerequisite.id: prerequisite, cheap.id: cheap}
        deadline = rng.uniform(2.6, 3.7)
    else:
        raise ValueError(kind)
    alternative = AssuranceOperation(
        id="alternative", cost=rng.uniform(2.5, 3.5),
        nominal_latency=1.0, conservative_latency=1.0,
        evidence_lifetime=12.0, coverage=frozenset({("w", "ev")}),
    )
    operations[alternative.id] = alternative
    return ASPProblem(
        obligations={"w": obligation}, operations=operations,
        temporal=TemporalConstraints(t_dead=deadline),
    )


def run_study() -> list[dict[str, object]]:
    records = []
    for kind in ("lifetime", "precedence"):
        for seed in range(6000, 6010):
            problem = make_case(kind, seed)
            initial = MasterILPSolver(problem).solve().candidate
            assert initial is not None
            initial_schedule = solve_authoritative_temporal(
                problem, initial.selected_operations, initial.witness_assignments,
            )
            refined = solve_decomposed_aas(problem)
            oracle = solve_exact_oracle(problem)
            records.append({
                "kind": kind, "seed": seed,
                "initial_cost": initial.cost,
                "no_refinement_feasible": initial_schedule.is_feasible,
                "refined_status": refined.status.value,
                "refined_cost": refined.total_cost,
                "oracle_status": oracle.status.value,
                "oracle_cost": oracle.total_cost,
                "cut_count": len(refined.conflict_trace),
                "cut_types": ";".join(c["cut_type"] for c in refined.conflict_trace),
                "iterations": refined.metadata.get("iterations"),
                "refined_runtime_ms": round(refined.metadata.get("decomposition_runtime_ms", 0.0), 4),
            })
    return records


if __name__ == "__main__":
    rows = run_study()
    path = Path(__file__).parent / "results" / "raw" / "rq6_cut_refinement.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} matched cut cases to {path}")
