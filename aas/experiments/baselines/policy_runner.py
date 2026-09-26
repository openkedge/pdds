"""Unified Policy Runner and Trial Execution Harness."""
from __future__ import annotations
import time
import hashlib
from aas.model import ASPProblem, Plan, SolutionStatus
from aas.runtime.virtual_clock import VirtualExecutionBackend
from aas.runtime.gateway import CACAdmissionGateway
from aas.runtime.adaptive import AdaptiveRuntimeExecutor
from experiments.accounting import (
    EvaluationMode,
    PrimaryOutcomeCategory,
    TrialOutcome,
    classify_primary_outcome,
)
from experiments.scenarios.common import ScenarioInstance
from experiments.baselines.b1_serial_forward import schedule_b1_serial_forward
from experiments.baselines.b2_greedy_portfolio import schedule_b2_greedy_portfolio
from experiments.baselines.b3_static_parallel import schedule_b3_static_parallel
from experiments.baselines.b4_full_aas import schedule_b4_full_aas
from experiments.baselines.b5_constraint_forward import schedule_b5_constraint_forward
from experiments.baselines.b6_separate_sched import schedule_b6_separate_sched
from experiments.baselines.b7_exact_oracle import schedule_b7_exact_oracle
from experiments.baselines.b8_resynthesis import schedule_b8_resynthesis


def run_trial(
    instance: ScenarioInstance,
    policy_name: str,
    evaluation_mode: EvaluationMode,
    experiment_id: str = "main_benchmark",
    latency_draws: dict[str, float] | None = None,
) -> TrialOutcome:
    """Execute a single trial under a designated policy and evaluation mode."""
    problem = instance.problem
    seed = instance.seed
    config_hash = hashlib.sha256(f"{instance.scenario_id}_{policy_name}_{evaluation_mode}_{seed}".encode()).hexdigest()[:12]

    start_plan_wallclock = time.perf_counter()

    # 1. Synthesize Initial Plan using Designated Policy
    pol_upper = policy_name.upper()
    if pol_upper in ("B1", "B1_SERIAL_FORWARD", "SERIAL_FORWARD"):
        pol_id = "B1_SERIAL_FORWARD"
        initial_plan = schedule_b1_serial_forward(problem)
    elif pol_upper in ("B2", "B2_GREEDY_PORTFOLIO", "GREEDY_PORTFOLIO"):
        pol_id = "B2_GREEDY_PORTFOLIO"
        initial_plan = schedule_b2_greedy_portfolio(problem)
    elif pol_upper in ("B3", "B3_STATIC_PARALLEL", "STATIC_PARALLEL"):
        pol_id = "B3_STATIC_PARALLEL"
        initial_plan = schedule_b3_static_parallel(problem)
    elif pol_upper in ("B4", "B4_FULL_AAS", "FULL_AAS", "AAS"):
        pol_id = "B4_FULL_AAS"
        initial_plan = schedule_b4_full_aas(problem)
    elif pol_upper in ("B5", "B5_CONSTRAINT_FORWARD", "CONSTRAINT_FORWARD"):
        pol_id = "B5_CONSTRAINT_FORWARD"
        initial_plan = schedule_b5_constraint_forward(problem)
    elif pol_upper in ("B6", "B6_SEPARATE_SCHED", "SEPARATE_SCHED"):
        pol_id = "B6_SEPARATE_SCHED"
        initial_plan = schedule_b6_separate_sched(problem)
    elif pol_upper in ("B7", "B7_EXACT_ORACLE", "EXACT_ORACLE"):
        pol_id = "B7_EXACT_ORACLE"
        initial_plan = schedule_b7_exact_oracle(problem)
    elif pol_upper in ("B8", "B8_RESYNTHESIS", "FULL_RESYNTHESIS"):
        pol_id = "B8_RESYNTHESIS"
        initial_plan = schedule_b8_resynthesis(problem)
    else:
        raise ValueError(f"Unknown policy name: {policy_name}")

    plan_wallclock_ms = (time.perf_counter() - start_plan_wallclock) * 1000.0

    # 2. Do not dispatch without a feasible plan. Preserve the distinction
    # between proven infeasibility and bounded search without a certificate.
    if not initial_plan.is_feasible:
        proven_infeasible = initial_plan.status == SolutionStatus.INFEASIBLE_PROVEN
        return TrialOutcome(
            experiment_id=experiment_id,
            scenario_name=instance.scenario_type,
            policy_name=pol_id,
            evaluation_mode=evaluation_mode,
            seed=seed,
            config_hash=config_hash,
            is_admitted=False,
            quorum_valid=False,
            efd_valid=False,
            freshness_valid=False,
            predicate_valid=True,
            version_valid=True,
            deadline_valid=False,
            budget_valid=True,
            gateway_authorized=False,
            all_violations=[f"Initial planner status: {initial_plan.status.value}"],
            primary_category=(
                PrimaryOutcomeCategory.SAFE_REFUSAL if proven_infeasible
                else PrimaryOutcomeCategory.PLANNING_INDETERMINATE
            ),
            dispatch_attempted=False,
            execution_latency=0.0,
            controller_wallclock_ms=plan_wallclock_ms,
            total_cost=0.0,
            tokens_consumed=0,
            risk_consumed=0.0,
            wasted_cost=0.0,
            repair_count=0,
            reused_receipts_count=0,
            discarded_receipts_count=0,
            replan_wallclock_ms=0.0,
            num_obligations=len(problem.obligations),
            num_operations_total=len(problem.operations),
            num_operations_selected=0,
            injected_fault_domains=instance.injected_fault_domains,
        )

    # 3. Setup Virtual Execution Backend with Injected Faults
    backend = VirtualExecutionBackend(seed=seed, default_state_version=instance.state_version, latency_draws=latency_draws)
    if instance.injected_fault_domains:
        fault_set = set(instance.injected_fault_domains)
        for op_id, op in problem.operations.items():
            if op.exposure_set and (op.exposure_set & fault_set):
                # Affected by injected fault domain: trigger refutation or failure
                backend.injected_refutations.add(op_id)

    # 4. Setup Gateway and Executor
    gateway = CACAdmissionGateway(problem, live_state_version=instance.state_version)
    enforce_gateway = (evaluation_mode == EvaluationMode.MODE_B_ENFORCED_GATEWAY)

    # Configure adaptive repair capabilities
    is_adaptive = pol_id in ("B4_FULL_AAS", "B8_RESYNTHESIS")
    reuse_receipts = (pol_id == "B4_FULL_AAS")

    executor = AdaptiveRuntimeExecutor(
        problem=problem,
        backend=backend,
        gateway=gateway,
        enforce_gateway=enforce_gateway,
        enable_incremental_repair=(pol_id != "B8_RESYNTHESIS"),
        enable_receipt_reuse=reuse_receipts,
        enable_repair=is_adaptive,
    )

    # 5. Execute Simulation Loop
    sim_status, decision, final_plan = executor.run(initial_plan=initial_plan)

    # 6. Extract Outcome Metrics
    dispatch_attempted = (executor.backend.current_time >= (initial_plan.dispatch_time - 1e-4))
    exec_latency = executor.backend.current_time

    # Cost accounting
    total_cost = executor.ledger.cost_commit
    tokens = executor.ledger.tokens_commit
    risk = executor.ledger.risk_commit

    # Determine violations & flags
    if decision is not None:
        is_admitted = decision.is_admitted
        quorum_valid = decision.quorum_valid
        efd_valid = decision.efd_valid
        freshness_valid = decision.freshness_valid
        predicate_valid = decision.predicate_valid
        version_valid = decision.version_valid
        deadline_valid = decision.deadline_valid
        budget_valid = decision.budget_valid
        violations = list(decision.violations)
    else:
        # Loop terminated before reaching gateway dispatch
        is_admitted = False
        quorum_valid = False
        efd_valid = False
        freshness_valid = False
        predicate_valid = (sim_status != SolutionStatus.INFEASIBLE_PROVEN)
        version_valid = True
        deadline_valid = (exec_latency <= problem.temporal.t_dead)
        budget_valid = (total_cost <= problem.budgets.cost_budget)
        violations = ["Simulation halted before gateway evaluation"]

    safe_refused = (not is_admitted and not dispatch_attempted) or (sim_status == SolutionStatus.INFEASIBLE_PROVEN)
    gateway_auth = is_admitted and enforce_gateway

    primary_cat = classify_primary_outcome(
        is_admitted=is_admitted,
        safe_refused=safe_refused,
        quorum_valid=quorum_valid,
        efd_valid=efd_valid,
        freshness_valid=freshness_valid,
        predicate_valid=predicate_valid,
        version_valid=version_valid,
        deadline_valid=deadline_valid,
        budget_valid=budget_valid,
    )

    wasted_cost = total_cost if not is_admitted else 0.0

    return TrialOutcome(
        experiment_id=experiment_id,
        scenario_name=instance.scenario_type,
        policy_name=pol_id,
        evaluation_mode=evaluation_mode,
        seed=seed,
        config_hash=config_hash,
        is_admitted=is_admitted,
        quorum_valid=quorum_valid,
        efd_valid=efd_valid,
        freshness_valid=freshness_valid,
        predicate_valid=predicate_valid,
        version_valid=version_valid,
        deadline_valid=deadline_valid,
        budget_valid=budget_valid,
        gateway_authorized=gateway_auth,
        all_violations=violations,
        primary_category=primary_cat,
        dispatch_attempted=dispatch_attempted,
        execution_latency=exec_latency,
        controller_wallclock_ms=plan_wallclock_ms + executor.total_repair_time_ms,
        total_cost=total_cost,
        tokens_consumed=tokens,
        risk_consumed=risk,
        wasted_cost=wasted_cost,
        repair_count=executor.repair_count,
        reused_receipts_count=executor.reused_receipts_count,
        discarded_receipts_count=executor.discarded_receipts_count,
        replan_wallclock_ms=executor.total_repair_time_ms,
        num_obligations=len(problem.obligations),
        num_operations_total=len(problem.operations),
        num_operations_selected=len(initial_plan.selected_operations) if initial_plan else 0,
        injected_fault_domains=instance.injected_fault_domains,
    )
