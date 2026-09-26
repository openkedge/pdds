"""Comprehensive Outcome Accounting and Evaluation Modes for AAS Experiments.

Supports:
- Mode A: Retrospective Scheduler Evaluation (Oracle scores candidate dispatches without blocking)
- Mode B: Enforced CAC Gateway (Authoritative gateway blocks invalid dispatches, triggering repair or safe refusal)
- Independent multi-dimensional failure tracking (All applicable failure reasons recorded)
- Mutually exclusive primary outcome classification via documented deterministic priority rule
"""
from __future__ import annotations
from enum import Enum
from typing import Any, Sequence
from pydantic import BaseModel, Field, ConfigDict


class EvaluationMode(str, Enum):
    MODE_A_RETROSPECTIVE = "MODE_A_RETROSPECTIVE"
    MODE_B_ENFORCED_GATEWAY = "MODE_B_ENFORCED_GATEWAY"


class PrimaryOutcomeCategory(str, Enum):
    VALID_ADMISSION = "VALID_ADMISSION"
    SAFE_REFUSAL = "SAFE_REFUSAL"
    PLANNING_INDETERMINATE = "PLANNING_INDETERMINATE"
    CORRELATED_FAILURE = "CORRELATED_FAILURE"
    STALE_FAILURE = "STALE_FAILURE"
    QUORUM_DEFICIENT = "QUORUM_DEFICIENT"
    PREDICATE_REFUTED = "PREDICATE_REFUTED"
    VERSION_CONFLICT = "VERSION_CONFLICT"
    DEADLINE_EXCEEDED = "DEADLINE_EXCEEDED"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class TrialOutcome(BaseModel):
    """Complete, multi-dimensional record of a single experimental trial."""
    experiment_id: str
    scenario_name: str
    policy_name: str
    evaluation_mode: EvaluationMode
    seed: int
    config_hash: str

    # Gateway / Oracle Evaluation Flags (Independent Dimensions)
    is_admitted: bool
    quorum_valid: bool
    efd_valid: bool
    freshness_valid: bool
    predicate_valid: bool
    version_valid: bool
    deadline_valid: bool
    budget_valid: bool
    gateway_authorized: bool

    # Complete list of all applicable failure reasons
    all_violations: list[str] = Field(default_factory=list)

    # Mutually exclusive primary outcome category
    primary_category: PrimaryOutcomeCategory

    # Performance and resource metrics
    dispatch_attempted: bool
    execution_latency: float = 0.0          # simulated time to dispatch / abort
    controller_wallclock_ms: float = 0.0    # CPU solver/planner time in ms
    total_cost: float = 0.0                 # financial expenditure
    tokens_consumed: int = 0                # token expenditure
    risk_consumed: float = 0.0              # risk expenditure
    wasted_cost: float = 0.0                # cost of unused/expired operations

    # Adaptive / replanning metrics
    repair_count: int = 0
    reused_receipts_count: int = 0
    discarded_receipts_count: int = 0
    replan_wallclock_ms: float = 0.0

    # Fault and structural metadata
    num_obligations: int = 0
    num_operations_total: int = 0
    num_operations_selected: int = 0
    injected_fault_domains: list[str] = Field(default_factory=list)
    raw_trace_path: str | None = None

    model_config = ConfigDict(frozen=True)


def classify_primary_outcome(
    is_admitted: bool,
    safe_refused: bool,
    quorum_valid: bool,
    efd_valid: bool,
    freshness_valid: bool,
    predicate_valid: bool,
    version_valid: bool,
    deadline_valid: bool,
    budget_valid: bool,
) -> PrimaryOutcomeCategory:
    """Documented deterministic priority hierarchy for mutually exclusive outcome classification.

    Priority hierarchy:
    1. VALID_ADMISSION (if admitted)
    2. SAFE_REFUSAL (if explicitly halted before dispatch due to safety/feasibility)
    3. PREDICATE_REFUTED (affirmative refutation)
    4. BUDGET_EXHAUSTED
    5. DEADLINE_EXCEEDED
    6. CORRELATED_FAILURE (EFD cut violation)
    7. STALE_FAILURE (freshness expiration)
    8. QUORUM_DEFICIENT (missing required witness count)
    9. VERSION_CONFLICT (stale state epoch)
    """
    if is_admitted:
        return PrimaryOutcomeCategory.VALID_ADMISSION
    if safe_refused:
        return PrimaryOutcomeCategory.SAFE_REFUSAL

    if not predicate_valid:
        return PrimaryOutcomeCategory.PREDICATE_REFUTED
    if not budget_valid:
        return PrimaryOutcomeCategory.BUDGET_EXHAUSTED
    if not deadline_valid:
        return PrimaryOutcomeCategory.DEADLINE_EXCEEDED
    if not efd_valid:
        return PrimaryOutcomeCategory.CORRELATED_FAILURE
    if not freshness_valid:
        return PrimaryOutcomeCategory.STALE_FAILURE
    if not quorum_valid:
        return PrimaryOutcomeCategory.QUORUM_DEFICIENT
    if not version_valid:
        return PrimaryOutcomeCategory.VERSION_CONFLICT

    return PrimaryOutcomeCategory.INTERNAL_ERROR
