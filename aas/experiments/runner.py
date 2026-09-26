"""Experiment Runner, Batch Orchestration, and Result Exporter."""
from __future__ import annotations
import os
import json
import csv
import time
from typing import Sequence
import pandas as pd
from experiments.accounting import EvaluationMode, TrialOutcome
from experiments.scenarios.common import ScenarioInstance
from experiments.baselines.policy_runner import run_trial


RESULTS_RAW_DIR = "/Users/joehe/openkedge/pdds/aas/experiments/results/raw"
RESULTS_SUMMARY_DIR = "/Users/joehe/openkedge/pdds/aas/experiments/results/summary"


def export_outcomes_to_csv(outcomes: Sequence[TrialOutcome], filepath: str) -> None:
    """Export a list of TrialOutcome objects to an immutable CSV file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if not outcomes:
        return
    fieldnames = list(outcomes[0].model_dump().keys())
    with open(filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for oc in outcomes:
            d = oc.model_dump()
            # Serialize complex types to JSON strings for CSV compatibility
            d["evaluation_mode"] = d["evaluation_mode"].value if hasattr(d["evaluation_mode"], "value") else str(d["evaluation_mode"])
            d["primary_category"] = d["primary_category"].value if hasattr(d["primary_category"], "value") else str(d["primary_category"])
            d["all_violations"] = json.dumps(d["all_violations"])
            d["injected_fault_domains"] = json.dumps(d["injected_fault_domains"])
            writer.writerow(d)


def export_outcomes_to_json(outcomes: Sequence[TrialOutcome], filepath: str) -> None:
    """Export a list of TrialOutcome objects to an immutable JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    data = [oc.model_dump() for oc in outcomes]
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2, default=str)


def run_experiment_batch(
    instances: Sequence[ScenarioInstance],
    policies: Sequence[str],
    evaluation_mode: EvaluationMode,
    experiment_id: str,
    output_prefix: str,
    verbose: bool = True,
) -> list[TrialOutcome]:
    """Execute a paired trial batch across instances and policies, saving raw results."""
    total_trials = len(instances) * len(policies)
    outcomes: list[TrialOutcome] = []
    trial_idx = 0
    start_time = time.perf_counter()

    if verbose:
        print(f"Starting {experiment_id}: {len(instances)} instances x {len(policies)} policies = {total_trials} total trials.")
        print(f"Evaluation Mode: {evaluation_mode.value}")

    for inst in instances:
        for pol in policies:
            trial_idx += 1
            outcome = run_trial(
                instance=inst,
                policy_name=pol,
                evaluation_mode=evaluation_mode,
                experiment_id=experiment_id,
            )
            outcomes.append(outcome)
            if verbose and (trial_idx % 20 == 0 or trial_idx == total_trials):
                elapsed = time.perf_counter() - start_time
                rate = trial_idx / elapsed if elapsed > 0 else 0
                print(f"  [{trial_idx}/{total_trials}] ({trial_idx/total_trials*100:.1f}%) "
                      f"Inst: {inst.scenario_id}, Pol: {outcome.policy_name}, "
                      f"Outcome: {outcome.primary_category.value}, "
                      f"Rate: {rate:.1f} trials/s")

    # Export immutable raw results
    csv_path = os.path.join(RESULTS_RAW_DIR, f"{output_prefix}_{evaluation_mode.value.lower()}.csv")
    json_path = os.path.join(RESULTS_RAW_DIR, f"{output_prefix}_{evaluation_mode.value.lower()}.json")
    export_outcomes_to_csv(outcomes, csv_path)
    export_outcomes_to_json(outcomes, json_path)

    if verbose:
        print(f"Completed {experiment_id}. Raw results exported to:")
        print(f"  CSV:  {csv_path}")
        print(f"  JSON: {json_path}")

    return outcomes
