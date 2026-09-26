"""ASP Problem definition and validation."""
from __future__ import annotations
from typing import Iterable
from pydantic import BaseModel, ConfigDict, Field, model_validator
from aas.model.obligation import Obligation
from aas.model.operation import AssuranceOperation


class MalformedASPError(Exception):
    """Raised when an ASP instance violates domain invariants or references unknown entities."""
    pass


class DependencyCycleError(MalformedASPError):
    """Raised when operation prerequisites contain a directed cycle."""
    pass


class ResourceBudgets(BaseModel):
    cost_budget: float = Field(default=float("inf"), ge=0.0, description="Financial expenditure bound B_$")
    max_latency: float = Field(default=float("inf"), ge=0.0, description="End-to-end wall-clock latency bound B_lat")
    token_budget: int = Field(default=10**9, ge=0, description="Cognitive reasoning tokens bound B_tok")
    risk_budget: float = Field(default=float("inf"), ge=0.0, description="Cumulative operational risk bound B_risk")
    k_max: int | None = Field(default=None, ge=1, description="Maximum concurrency K_max (None = infinity)")

    model_config = ConfigDict(frozen=True)


class TemporalConstraints(BaseModel):
    t0: float = Field(default=0.0, ge=0.0, description="Scheduling epoch t_0")
    t_dead: float = Field(..., gt=0.0, description="Hard proposal deadline T_dead")
    delta_exec: float = Field(default=0.0, ge=0.0, description="Protected execution window duration delta_exec")
    delta_disp: float = Field(default=0.0, ge=0.0, description="Gateway dispatch network transit delay delta_disp")
    delta_verify: float = Field(default=0.0, ge=0.0, description="Receipt verification duration delta_verify")
    delta_mint: float = Field(default=0.0, ge=0.0, description="Certificate minting duration delta_mint")
    epsilon_skew: float = Field(default=0.0, ge=0.0, description="Clock synchronization uncertainty bound epsilon_skew")
    epsilon_guard: float = Field(default=0.0, ge=0.0, description="Operational safety buffer epsilon_guard")
    grid_step: float = Field(default=0.1, gt=0.0, description="Grid search step size tau_grid")

    @property
    def delta_ready(self) -> float:
        """Total post-completion lead time: delta_ready = delta_verify + delta_mint + delta_disp."""
        return self.delta_verify + self.delta_mint + self.delta_disp

    @model_validator(mode="after")
    def validate_deadline(self) -> TemporalConstraints:
        if self.t_dead <= self.t0:
            raise ValueError(f"Deadline T_dead ({self.t_dead}) must be greater than epoch t_0 ({self.t0})")
        return self

    model_config = ConfigDict(frozen=True)


class ASPProblem(BaseModel):
    obligations: dict[str, Obligation] = Field(..., min_length=1)
    operations: dict[str, AssuranceOperation] = Field(default_factory=dict)
    fault_domains: frozenset[str] = Field(default_factory=frozenset)
    budgets: ResourceBudgets = Field(default_factory=ResourceBudgets)
    temporal: TemporalConstraints

    def get_exposure_set(self, op_id: str) -> frozenset[str]:
        """Return conservative exposure set X(a). If unspecified or empty, defaults to full fault domain universe."""
        op = self.operations.get(op_id)
        if op is None or op.exposure_set is None or len(op.exposure_set) == 0:
            return self.fault_domains
        return op.exposure_set

    def check_eligibility(self, op_id: str, obl_id: str) -> bool:
        """Check whether operation can produce acceptable evidence for obligation."""
        op = self.operations.get(op_id)
        obl = self.obligations.get(obl_id)
        if not op or not obl:
            return False
        for target_obl, ev_class in op.coverage:
            if target_obl == obl_id and ev_class in obl.accepted_evidence_classes:
                return True
        return False

    def get_prerequisite_closure(self, op_ids: Iterable[str]) -> frozenset[str]:
        """Compute transitive closure of operational prerequisites Anc_{D_op}(op_ids)."""
        closure: set[str] = set()
        queue = list(op_ids)
        while queue:
            curr = queue.pop()
            if curr in closure:
                continue
            closure.add(curr)
            op = self.operations.get(curr)
            if op:
                for pre in op.prerequisites:
                    if pre not in closure:
                        queue.append(pre)
        return frozenset(closure)

    def validate_well_formedness(self) -> None:
        """Perform rigorous semantic integrity checks on problem inputs."""
        # Check all operations have prerequisites that exist
        for op_id, op in self.operations.items():
            for pre_id in op.prerequisites:
                if pre_id not in self.operations:
                    raise MalformedASPError(
                        f"Operation {op_id} references non-existent prerequisite {pre_id}"
                    )
            for cov_obl, ev_class in op.coverage:
                if cov_obl not in self.obligations:
                    raise MalformedASPError(
                        f"Operation {op_id} declares coverage for non-existent obligation {cov_obl}"
                    )

        # Check for dependency cycles in prerequisites using Kahn algorithm / DFS
        in_degree = {op_id: 0 for op_id in self.operations}
        adj: dict[str, list[str]] = {op_id: [] for op_id in self.operations}
        for op_id, op in self.operations.items():
            for pre_id in op.prerequisites:
                adj[pre_id].append(op_id)
                in_degree[op_id] += 1

        ready = [op_id for op_id, deg in in_degree.items() if deg == 0]
        visited_count = 0
        while ready:
            curr = ready.pop(0)
            visited_count += 1
            for succ in adj[curr]:
                in_degree[succ] -= 1
                if in_degree[succ] == 0:
                    ready.append(succ)

        if visited_count < len(self.operations):
            raise DependencyCycleError("Directed operational prerequisite cycle detected in operations catalogue.")

    model_config = ConfigDict(frozen=True)
