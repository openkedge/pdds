"""Assurance Dependency Graph (ADG) and Consequential Diagnostic Admission Engine."""
from __future__ import annotations
from typing import Mapping, Sequence
from pydantic import BaseModel, Field, ConfigDict
from aas.model import AssuranceOperation, Obligation


class ADGNode(BaseModel):
    id: str
    is_action: bool
    risk_level: float = 0.0
    dependencies: list[str] = Field(default_factory=list)

    model_config = ConfigDict(frozen=True)


class ConsequentialAdmissionVerdict(BaseModel):
    is_admissible: bool
    max_depth: int
    total_diagnostic_cost: float
    total_diagnostic_operations: int
    is_stratified: bool
    contains_cycle: bool
    violations: list[str] = Field(default_factory=list)

    model_config = ConfigDict(frozen=True)


class ConsequentialDiagnosticEngine:
    """Validates Section 6 Risk Stratification and bounded ADG expansion."""

    def __init__(self, risk_threshold_tau: float = 1.0, max_recursion_depth: int = 4):
        self.tau = risk_threshold_tau
        self.max_depth = max_recursion_depth

    def evaluate_diagnostic_tree(
        self,
        root_action_id: str,
        root_risk: float,
        diagnostic_subplans: Mapping[str, Sequence[AssuranceOperation]],
        action_risks: Mapping[str, float],
    ) -> ConsequentialAdmissionVerdict:
        """Evaluate ADG risk stratification and cycle freedom."""
        violations: list[str] = []
        visited = set()
        in_stack = set()
        has_cycle = False
        max_seen_depth = 0
        total_cost = 0.0
        total_ops = 0
        is_stratified = True

        def dfs(current_action: str, current_risk: float, depth: int):
            nonlocal has_cycle, max_seen_depth, total_cost, total_ops, is_stratified
            max_seen_depth = max(max_seen_depth, depth)

            if current_action in in_stack:
                has_cycle = True
                violations.append(f"ADG directed cycle detected through action {current_action}.")
                return

            if current_action in visited:
                return

            visited.add(current_action)
            in_stack.add(current_action)

            sub_ops = diagnostic_subplans.get(current_action, [])
            for sub_op in sub_ops:
                total_ops += 1
                total_cost += sub_op.cost
                sub_risk = action_risks.get(sub_op.id, sub_op.risk)

                # Check strict risk stratification: rho(sub_op) < rho(current_action)
                if sub_risk >= current_risk:
                    is_stratified = False
                    violations.append(
                        f"Risk stratification violation: diagnostic {sub_op.id} (risk {sub_risk}) "
                        f"is not strictly lower than caller {current_action} (risk {current_risk})."
                    )

                if depth + 1 > self.max_depth:
                    violations.append(
                        f"Maximum recursion depth {self.max_depth} exceeded at diagnostic {sub_op.id}."
                    )
                else:
                    dfs(sub_op.id, sub_risk, depth + 1)

            in_stack.remove(current_action)

        dfs(root_action_id, root_risk, depth=0)

        is_admissible = (not has_cycle) and is_stratified and (len(violations) == 0)
        return ConsequentialAdmissionVerdict(
            is_admissible=is_admissible,
            max_depth=max_seen_depth,
            total_diagnostic_cost=total_cost,
            total_diagnostic_operations=total_ops,
            is_stratified=is_stratified,
            contains_cycle=has_cycle,
            violations=violations,
        )
