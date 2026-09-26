"""Planner uncertainty must remain distinct from proven infeasibility."""

from aas.model import Plan, SolutionStatus
from experiments.accounting import EvaluationMode, PrimaryOutcomeCategory
from experiments.baselines import policy_runner
from experiments.scenarios.benchmark import generate_benchmark_instance


def test_trial_records_uncertified_planning_result(monkeypatch):
    instance = generate_benchmark_instance(
        scenario_type="postgres", seed=4000, instance_index=0,
        kappa_E_target=2, inject_faults=False,
    )
    monkeypatch.setattr(
        policy_runner, "schedule_b4_full_aas",
        lambda problem: Plan(status=SolutionStatus.INDETERMINATE),
    )

    outcome = policy_runner.run_trial(
        instance, "B4", EvaluationMode.MODE_A_RETROSPECTIVE,
    )

    assert outcome.primary_category == PrimaryOutcomeCategory.PLANNING_INDETERMINATE
    assert not outcome.dispatch_attempted
    assert "INDETERMINATE" in outcome.all_violations[0]
