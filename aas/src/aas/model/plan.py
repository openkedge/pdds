"""Assurance Plan representation and statuses."""
from __future__ import annotations
from enum import Enum
from typing import Any
from pydantic import BaseModel, ConfigDict, Field


class SolutionStatus(str, Enum):
    OPTIMAL = "OPTIMAL"
    FEASIBLE_NOT_PROVEN_OPTIMAL = "FEASIBLE_NOT_PROVEN_OPTIMAL"
    INFEASIBLE_PROVEN = "INFEASIBLE_PROVEN"
    TIMEOUT_NO_INCUMBENT = "TIMEOUT_NO_INCUMBENT"
    INDETERMINATE = "INDETERMINATE"
    UNSUPPORTED = "UNSUPPORTED"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class Plan(BaseModel):
    status: SolutionStatus
    selected_operations: frozenset[str] = Field(default_factory=frozenset)
    transitive_prerequisites: frozenset[str] = Field(default_factory=frozenset)
    witness_assignments: dict[str, frozenset[str]] = Field(default_factory=dict)
    non_witness_operations: frozenset[str] = Field(default_factory=frozenset)
    start_times: dict[str, float] = Field(default_factory=dict)
    completion_times: dict[str, float] = Field(default_factory=dict)
    dispatch_time: float = Field(default=0.0)
    total_cost: float = Field(default=0.0)
    total_tokens: int = Field(default=0)
    total_risk: float = Field(default=0.0)
    total_latency: float = Field(default=0.0)
    conflict_trace: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_feasible(self) -> bool:
        return self.status in (SolutionStatus.OPTIMAL, SolutionStatus.FEASIBLE_NOT_PROVEN_OPTIMAL)

    model_config = ConfigDict(frozen=True)
