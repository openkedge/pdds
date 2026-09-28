"""Authoritative CAC Admission Gateway and Evaluation Oracle."""
from __future__ import annotations
from typing import Sequence, Mapping
from pydantic import BaseModel, Field, ConfigDict
from aas.model import ASPProblem
from aas.epistemic.diversity import validate_efd_diversity
from aas.runtime.virtual_clock import EvidenceReceipt
from aas.runtime.ledger import ResourceLedger


class AdmissionDecision(BaseModel):
    is_admitted: bool
    quorum_valid: bool = True
    efd_valid: bool = True
    freshness_valid: bool = True
    version_valid: bool = True
    predicate_valid: bool = True
    deadline_valid: bool = True
    budget_valid: bool = True
    violations: list[str] = Field(default_factory=list)
    primary_failure_category: str | None = None  # CORRELATED, STALE, DEADLINE, VERSION, REFUTED, BUDGET

    model_config = ConfigDict(frozen=True)


class CACAdmissionGateway:
    """Authoritative admission evaluator enforcing Definition 4 and Theorem 1 at dispatch boundary."""

    def __init__(self, problem: ASPProblem, live_state_version: str = "v1"):
        self.problem = problem
        self.live_state_version = live_state_version

    def evaluate_manifest(
        self,
        manifest_receipts: Mapping[str, Sequence[EvidenceReceipt]],
        dispatch_time: float,
        ledger: ResourceLedger | None = None,
        required_ops_completions: Mapping[str, float] | None = None,
    ) -> AdmissionDecision:
        """Evaluate witness manifest at gateway dispatch time."""
        tc = self.problem.temporal
        b = self.problem.budgets

        quorum_valid = True
        efd_valid = True
        freshness_valid = True
        version_valid = True
        predicate_valid = True
        deadline_valid = True
        budget_valid = True
        violations: list[str] = []

        exposure_map = {op_id: self.problem.get_exposure_set(op_id) for op_id in self.problem.operations}

        # 1. Quorum and EFD
        for obl_id, obl in self.problem.obligations.items():
            rcpts = manifest_receipts.get(obl_id, [])
            # Check refutation
            if any(r.is_refutation for r in rcpts):
                predicate_valid = False
                violations.append(f"Obligation {obl_id} affirmative refutation encountered.")

            # Check eligibility
            valid_w: set[str] = set()
            for r in rcpts:
                if self.problem.check_eligibility(r.operation_id, obl_id):
                    valid_w.add(r.operation_id)
                    # A receipt may reveal dependencies absent from the catalogue.
                    # Include both; never let receipt metadata erase modeled roots.
                    exposure_map[r.operation_id] = exposure_map[r.operation_id] | r.exposure_set
                else:
                    violations.append(f"Receipt {r.receipt_id} ineligible for {obl_id}.")

            if len(valid_w) < obl.quorum_cardinality:
                quorum_valid = False
                violations.append(
                    f"Quorum failure on {obl_id}: {len(valid_w)} valid < required {obl.quorum_cardinality}."
                )

            # EFD check
            efd_res = validate_efd_diversity(
                witness_ids=valid_w,
                exposure_map=exposure_map,
                fault_domain_universe=self.problem.fault_domains,
                required_threshold=obl.efd_threshold,
                quorum_cardinality=obl.quorum_cardinality,
            )
            if not efd_res.is_valid:
                efd_valid = False
                violations.append(f"EFD diversity failure on {obl_id}: {efd_res.explanation}")

        # 2. State Version Vector
        for obl_id, rcpts in manifest_receipts.items():
            for r in rcpts:
                if r.state_version != self.live_state_version:
                    version_valid = False
                    violations.append(
                        f"Receipt {r.receipt_id} state version ({r.state_version}) "
                        f"mismatches live state version ({self.live_state_version})."
                    )

        # 3. Theorem 1 Freshness & Dispatch Readiness
        if required_ops_completions:
            max_c = max(required_ops_completions.values(), default=0.0)
            earliest_disp = max_c + tc.delta_ready
            if dispatch_time < earliest_disp - 1e-9:
                freshness_valid = False
                violations.append(
                    f"Dispatch time {dispatch_time:.3f}s precedes readiness lead time {earliest_disp:.3f}s."
                )

        # Expiration check across execution window
        for obl_id, rcpts in manifest_receipts.items():
            obl = self.problem.obligations.get(obl_id)
            if not obl:
                continue
            for r in rcpts:
                eff_life = min(obl.freshness_lifetime, r.lifespan)
                exp_gw = r.observation_time + eff_life - tc.epsilon_skew
                if dispatch_time + tc.delta_exec > exp_gw + 1e-9:
                    freshness_valid = False
                    violations.append(
                        f"Witness receipt {r.receipt_id} expired on gateway clock at {exp_gw:.3f}s "
                        f"before execution window completed ({dispatch_time + tc.delta_exec:.3f}s)."
                    )

        # 4. Deadline
        if dispatch_time + tc.delta_exec > tc.t_dead + 1e-9:
            deadline_valid = False
            violations.append(
                f"Execution window completion {dispatch_time + tc.delta_exec:.3f}s exceeds deadline {tc.t_dead:.3f}s."
            )

        # 5. Ledger Budgets
        if ledger:
            if ledger.cost_commit > b.cost_budget + 1e-9:
                budget_valid = False
                violations.append(f"Cost committed {ledger.cost_commit:.2f} > budget {b.cost_budget:.2f}.")
            if ledger.tokens_commit > b.token_budget:
                budget_valid = False
                violations.append(f"Tokens committed {ledger.tokens_commit} > budget {b.token_budget}.")
            if ledger.risk_commit > b.risk_budget + 1e-9:
                budget_valid = False
                violations.append(f"Risk committed {ledger.risk_commit:.2f} > budget {b.risk_budget:.2f}.")

        is_admitted = (
            quorum_valid and
            efd_valid and
            freshness_valid and
            version_valid and
            predicate_valid and
            deadline_valid and
            budget_valid
        )

        # Determine mutually exclusive primary failure category
        # Hierarchy: 1. Correlated, 2. Stale, 3. Version, 4. Refuted, 5. Deadline/Budget
        primary_cat = None
        if not is_admitted:
            if not efd_valid:
                primary_cat = "CORRELATED_FAILURE"
            elif not freshness_valid:
                primary_cat = "STALE_FAILURE"
            elif not version_valid:
                primary_cat = "VERSION_CONFLICT"
            elif not predicate_valid:
                primary_cat = "PREDICATE_REFUTED"
            elif not deadline_valid or not budget_valid:
                primary_cat = "BUDGET_DEADLINE_EXCEEDED"
            else:
                primary_cat = "QUORUM_INSUFFICIENT"

        return AdmissionDecision(
            is_admitted=is_admitted,
            quorum_valid=quorum_valid,
            efd_valid=efd_valid,
            freshness_valid=freshness_valid,
            version_valid=version_valid,
            predicate_valid=predicate_valid,
            deadline_valid=deadline_valid,
            budget_valid=budget_valid,
            violations=violations,
            primary_failure_category=primary_cat,
        )
