"""Atomic Adaptive Plan Repair Transaction (Algorithm 2) and Execution Loop (Algorithm 3)."""
from __future__ import annotations
import time
from typing import Any, Mapping, Sequence
from aas.model import ASPProblem, Plan, SolutionStatus, Obligation
from aas.runtime.ledger import ResourceLedger
from aas.runtime.virtual_clock import VirtualExecutionBackend, EvidenceReceipt
from aas.runtime.gateway import CACAdmissionGateway, AdmissionDecision
from aas.optimization.decomposition import solve_decomposed_aas


class ExecutionTraceRecord:
    def __init__(
        self,
        time_point: float,
        event_type: str,
        generation: int,
        details: dict[str, Any],
    ):
        self.time_point = time_point
        self.event_type = event_type
        self.generation = generation
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        return {
            "time": self.time_point,
            "event_type": self.event_type,
            "generation": self.generation,
            "details": self.details,
        }


class AdaptiveRuntimeExecutor:
    """Simulated adaptive runtime executor running Algorithm 2 & 3."""

    def __init__(
        self,
        problem: ASPProblem,
        backend: VirtualExecutionBackend,
        gateway: CACAdmissionGateway,
        enforce_gateway: bool = True,
        enable_incremental_repair: bool = True,
        enable_receipt_reuse: bool = True,
        enable_repair: bool = True,
    ):
        self.problem = problem
        self.backend = backend
        self.gateway = gateway
        self.enforce_gateway = enforce_gateway
        self.enable_incremental_repair = enable_incremental_repair
        self.enable_receipt_reuse = enable_receipt_reuse
        self.enable_repair = enable_repair

        # Resource ledger initialized with problem budgets
        b = problem.budgets
        self.ledger = ResourceLedger(
            total_cost=b.cost_budget,
            total_tokens=b.token_budget,
            total_risk=b.risk_budget,
        )

        self.generation = 0
        self.active_plan: Plan | None = None
        self.receipt_store: list[EvidenceReceipt] = []
        self.trace: list[ExecutionTraceRecord] = []
        self.launched_ops: set[str] = set()
        self.completed_ops: set[str] = set()
        self.op_completion_times: dict[str, float] = {}
        self.unavailable_ops: set[str] = set()

        self.repair_count = 0
        self.reused_receipts_count = 0
        self.discarded_receipts_count = 0
        self.total_repair_time_ms = 0.0

    def run(self, initial_plan: Plan | None = None) -> tuple[SolutionStatus, AdmissionDecision | None, Plan | None]:
        """Execute full end-to-end assurance loop (Algorithm 3)."""
        tc = self.problem.temporal
        t_dead = tc.t_dead

        # 1. Synthesize initial plan if not provided
        if initial_plan is None:
            synth_start = time.perf_counter()
            initial_plan = solve_decomposed_aas(self.problem)
            self.trace.append(ExecutionTraceRecord(
                self.backend.current_time,
                "INITIAL_PLAN_SYNTHESIS",
                self.generation,
                {"status": initial_plan.status.value, "time_ms": (time.perf_counter() - synth_start) * 1000.0},
            ))

        if not initial_plan.is_feasible:
            self.trace.append(ExecutionTraceRecord(
                self.backend.current_time,
                "INITIAL_PLAN_UNAVAILABLE",
                self.generation,
                {"status": initial_plan.status.value},
            ))
            return initial_plan.status, None, initial_plan

        self.active_plan = initial_plan
        # Reserve cost for selected operations in initial plan
        for op_id in self.active_plan.selected_operations:
            op = self.problem.operations[op_id]
            self.ledger.reserve(op.cost, op.tokens, op.risk)

        # 2. Main execution loop
        while self.backend.current_time < t_dead:
            # Check ready operations to launch
            if self.active_plan:
                for op_id in sorted(list(self.active_plan.selected_operations)):
                    if op_id not in self.launched_ops:
                        scheduled_start = self.active_plan.start_times.get(op_id, 0.0)
                        # Check prerequisites completed
                        op = self.problem.operations[op_id]
                        prereqs_done = all(pre in self.completed_ops for pre in op.prerequisites)

                        if prereqs_done and self.backend.current_time >= scheduled_start - 1e-9:
                            # Commit budget
                            self.ledger.commit(op.cost, op.tokens, op.risk)
                            self.launched_ops.add(op_id)
                            # Find target obligations
                            target_obls = [obl for obl, w_set in self.active_plan.witness_assignments.items() if op_id in w_set]
                            handle = self.backend.launch_operation(op, self.generation, target_obligation_ids=target_obls)
                            self.trace.append(ExecutionTraceRecord(
                                self.backend.current_time,
                                "OPERATION_LAUNCHED",
                                self.generation,
                                {"op_id": op_id, "job_id": handle.job_id, "cost": op.cost},
                            ))

            # Check if all required operations completed and target dispatch reached
            if self.active_plan and all(op in self.completed_ops for op in self.active_plan.selected_operations):
                if self.backend.current_time >= self.active_plan.dispatch_time - 1e-9:
                    # Gateway evaluation
                    decision = self._evaluate_at_gateway()
                    if decision.is_admitted or not self.enforce_gateway:
                        self.trace.append(ExecutionTraceRecord(
                            self.backend.current_time,
                            "DISPATCH_AUTHORIZED" if decision.is_admitted else "DISPATCH_ATTEMPTED_UNENFORCED",
                            self.generation,
                            {"decision": decision.model_dump()},
                        ))
                        return (SolutionStatus.OPTIMAL if decision.is_admitted else SolutionStatus.INTERNAL_ERROR), decision, self.active_plan
                    else:
                        # Gateway rejected: attempt repair or safe refusal
                        self.trace.append(ExecutionTraceRecord(
                            self.backend.current_time,
                            "GATEWAY_REJECTED",
                            self.generation,
                            {"violations": decision.violations, "category": decision.primary_failure_category},
                        ))
                        # Trigger repair for gateway violation
                        repaired = self._trigger_adaptive_repair(trigger_reason=decision.primary_failure_category or "GATEWAY_VIOLATION")
                        if not repaired:
                            return SolutionStatus.FEASIBLE_NOT_PROVEN_OPTIMAL, decision, self.active_plan

            # Check if all completed and dispatch can occur
            if self.active_plan and all(op in self.completed_ops for op in self.active_plan.selected_operations):
                self.backend.current_time = max(self.backend.current_time, self.active_plan.dispatch_time)
                decision = self._evaluate_at_gateway()
                if decision.is_admitted or not self.enforce_gateway:
                    self.trace.append(ExecutionTraceRecord(
                        self.backend.current_time,
                        "DISPATCH_AUTHORIZED" if decision.is_admitted else "DISPATCH_ATTEMPTED_UNENFORCED",
                        self.generation,
                        {"decision": decision.model_dump()},
                    ))
                    return (SolutionStatus.OPTIMAL if decision.is_admitted else SolutionStatus.INTERNAL_ERROR), decision, self.active_plan

            # Advance virtual clock
            if self.active_plan:
                ready_starts = [
                    self.active_plan.start_times.get(op_id, 0.0)
                    for op_id in self.active_plan.selected_operations - self.launched_ops
                    if all(pre in self.completed_ops for pre in self.problem.operations[op_id].prerequisites)
                    and self.active_plan.start_times.get(op_id, 0.0) > self.backend.current_time + 1e-9
                ]
                if ready_starts and (not self.backend.event_queue or min(ready_starts) < self.backend.event_queue[0].timestamp - 1e-9):
                    self.backend.current_time = min(ready_starts)
                    continue
            event = self.backend.advance_to_next_event()
            if event is None:
                if self.active_plan and all(op in self.completed_ops for op in self.active_plan.selected_operations):
                    self.backend.current_time = max(self.backend.current_time, self.active_plan.dispatch_time)
                    decision = self._evaluate_at_gateway()
                    if decision.is_admitted or not self.enforce_gateway:
                        return (SolutionStatus.OPTIMAL if decision.is_admitted else SolutionStatus.INTERNAL_ERROR), decision, self.active_plan
                    break
                if self.active_plan:
                    unlaunched = [
                        op for op in self.active_plan.selected_operations - self.launched_ops
                        if all(pre in self.completed_ops for pre in self.problem.operations[op].prerequisites)
                    ]
                    if unlaunched:
                        next_s = min(self.active_plan.start_times.get(op, 0.0) for op in unlaunched)
                        self.backend.current_time = max(self.backend.current_time, next_s)
                        continue
                break

            self.trace.append(ExecutionTraceRecord(
                self.backend.current_time,
                f"EVENT_{event.event_type}",
                self.generation,
                {"op": event.operation_id, "payload": event.payload},
            ))

            if event.event_type == "REFUTATION":
                # Affirmative refutation: safe refusal
                self.backend.cancel_all()
                self.trace.append(ExecutionTraceRecord(
                    self.backend.current_time,
                    "SAFE_REFUSAL_REFUTED",
                    self.generation,
                    {"reason": "Predicate affirmatively refuted"},
                ))
                return SolutionStatus.INFEASIBLE_PROVEN, None, self.active_plan

            elif event.event_type == "COMPLETED":
                if event.operation_id:
                    self.completed_ops.add(event.operation_id)
                    self.op_completion_times[event.operation_id] = self.backend.current_time
                receipts = event.payload.get("receipts", [])
                for r in receipts:
                    self.receipt_store.append(r)

            elif event.event_type in ("FAILED", "TIMEOUT"):
                # Operation fault or timeout: trigger adaptive repair
                repaired = self._trigger_adaptive_repair(trigger_reason=f"OPERATION_{event.event_type}_{event.operation_id}", failed_operation_id=event.operation_id)
                if not repaired:
                    return SolutionStatus.INDETERMINATE, None, self.active_plan

            elif event.event_type == "STATE_SHIFT":
                # Environmental state shift or risk escalation
                repaired = self._trigger_adaptive_repair(trigger_reason="STATE_SHIFT_RISK_ESCALATION", event_payload=event.payload)
                if not repaired:
                    return SolutionStatus.INDETERMINATE, None, self.active_plan

        # Reached deadline without valid dispatch: safe refusal
        self.backend.cancel_all()
        final_decision = self._evaluate_at_gateway() if self.active_plan else None
        self.trace.append(ExecutionTraceRecord(
            self.backend.current_time,
            "SAFE_REFUSAL_DEADLINE_EXCEEDED",
            self.generation,
            {"t_now": self.backend.current_time, "t_dead": t_dead},
        ))
        return SolutionStatus.TIMEOUT_NO_INCUMBENT, final_decision, self.active_plan

    def _evaluate_at_gateway(self) -> AdmissionDecision:
        manifest_rcpts: dict[str, list[EvidenceReceipt]] = {}
        if self.active_plan:
            for obl_id, witnesses in self.active_plan.witness_assignments.items():
                manifest_rcpts[obl_id] = [r for r in self.receipt_store if r.operation_id in witnesses]

        selected = self.active_plan.selected_operations if self.active_plan else frozenset()
        completions = {op_id: self.op_completion_times[op_id] for op_id in selected & self.completed_ops if op_id in self.op_completion_times}
        disp_time = max(self.active_plan.dispatch_time, self.backend.current_time) if self.active_plan else self.backend.current_time
        return self.gateway.evaluate_manifest(
            manifest_receipts=manifest_rcpts,
            dispatch_time=disp_time,
            ledger=self.ledger,
            required_ops_completions=completions,
        )

    def _trigger_adaptive_repair(self, trigger_reason: str, event_payload: dict[str, Any] | None = None, failed_operation_id: str | None = None) -> bool:
        """Execute Algorithm 2 (Atomic Adaptive Plan Repair Transaction)."""
        if not self.enable_repair:
            return False
        if self.backend.current_time >= self.problem.temporal.t_dead:
            return False
        repair_start = time.perf_counter()
        self.repair_count += 1
        if failed_operation_id:
            self.unavailable_ops.add(failed_operation_id)
        if event_payload and "new_version" in event_payload:
            self.gateway.live_state_version = event_payload["new_version"]
        if event_payload and "new_obligations" in event_payload:
            for new_obl_data in event_payload["new_obligations"]:
                new_obl = Obligation.model_validate(new_obl_data)
                self.problem.obligations[new_obl.id] = new_obl

        # A new generation cannot depend on still-running work from the old one.
        self.backend.cancel_all()
        if self.active_plan:
            for op_id in self.active_plan.selected_operations - self.launched_ops:
                op = self.problem.operations[op_id]
                self.ledger.refund(op.cost, op.tokens, op.risk)
        # Canceled operations may be relaunched at additional committed cost.
        # Their old launch does not make them completed evidence.
        self.launched_ops.intersection_update(self.completed_ops)

        def residual_problem(obligations: dict[str, Obligation], excluded: set[str], reusable: dict[str, EvidenceReceipt] | None = None) -> ASPProblem:
            operations = {}
            reusable = reusable or {}
            for op_id, op in self.problem.operations.items():
                if op_id in excluded and op_id not in reusable:
                    continue
                if op_id in reusable:
                    receipt = reusable[op_id]
                    coverage = frozenset((o, e) for o, e in op.coverage if o in obligations and e == receipt.evidence_class)
                    if not coverage:
                        continue
                    remaining = min(
                        receipt.observation_time + min(receipt.lifespan, obligations[o].freshness_lifetime)
                        - self.problem.temporal.epsilon_skew - self.backend.current_time
                        for o, _ in coverage
                    )
                    operations[op_id] = op.model_copy(update={
                        "cost": 0.0, "tokens": 0, "risk": 0.0,
                        "nominal_latency": 1e-6, "conservative_latency": 1e-6,
                        "evidence_lifetime": max(remaining, 1e-6),
                        "coverage": coverage, "prerequisites": frozenset(),
                    })
                else:
                    if any(p in excluded and p not in self.completed_ops for p in op.prerequisites):
                        continue
                    operations[op_id] = op.model_copy(update={
                        "coverage": frozenset((o, e) for o, e in op.coverage if o in obligations),
                        "prerequisites": frozenset(p for p in op.prerequisites if p not in self.completed_ops),
                    })
            return ASPProblem(
                obligations=obligations,
                operations=operations,
                fault_domains=self.problem.fault_domains,
                budgets=self.problem.budgets.model_copy(update={
                    "cost_budget": max(0.0, self.ledger.cost_rem),
                    "token_budget": self.ledger.tokens_rem,
                    "risk_budget": max(0.0, self.ledger.risk_rem),
                }),
                temporal=self.problem.temporal.model_copy(update={"t0": self.backend.current_time}),
            )

        # Check if full resynthesis baseline mode
        if not self.enable_incremental_repair:
            self.receipt_store.clear()
            self.launched_ops.clear()
            self.completed_ops.clear()
            self.op_completion_times.clear()
            synth_res = solve_decomposed_aas(residual_problem(self.problem.obligations, self.unavailable_ops))
            elapsed_ms = (time.perf_counter() - repair_start) * 1000.0
            self.total_repair_time_ms += elapsed_ms
            if synth_res.is_feasible:
                if not self.ledger.can_reserve(synth_res.total_cost, synth_res.total_tokens, synth_res.total_risk):
                    return False
                for op_id in synth_res.selected_operations:
                    op = self.problem.operations[op_id]
                    if not self.ledger.reserve(op.cost, op.tokens, op.risk):
                        return False
                self.active_plan = synth_res
                self.generation += 1
                return True
            return False

        # Step 4: Identify reusable receipts
        live_version = self.backend.state_version
        reusable_receipts: list[EvidenceReceipt] = []
        if self.enable_receipt_reuse:
            for r in self.receipt_store:
                # State version must match live version
                if (r.state_version == live_version and not r.is_refutation
                        and r.observation_time + r.lifespan - self.problem.temporal.epsilon_skew + 1e-9
                        >= self.backend.current_time + self.problem.temporal.delta_ready + self.problem.temporal.delta_exec):
                    reusable_receipts.append(r)
                else:
                    self.discarded_receipts_count += 1
        else:
            self.discarded_receipts_count += len(self.receipt_store)
            self.receipt_store.clear()
            # Without reuse, successful operations must be executed again.
            self.launched_ops.clear()
            self.completed_ops.clear()
            self.op_completion_times.clear()

        # A completed receipt is represented as a zero-cost observation proxy.
        # The master then checks quorum and diversity jointly with new witnesses.
        reuse_by_op = {r.operation_id: r for r in reusable_receipts}
        for op_id in self.completed_ops - reuse_by_op.keys():
            self.launched_ops.discard(op_id)
            self.op_completion_times.pop(op_id, None)
        self.completed_ops.intersection_update(reuse_by_op.keys())
        self.receipt_store = [r for r in self.receipt_store if r.operation_id in reuse_by_op]
        for _ in range(len(reuse_by_op) + 1):
            sub_problem = residual_problem(self.problem.obligations, self.launched_ops | self.unavailable_ops, reuse_by_op)
            sub_plan = solve_decomposed_aas(sub_problem)
            if not sub_plan.is_feasible:
                break
            # A proxy cannot reset the observation timestamp. Remove receipts
            # that would expire at the proposed dispatch and solve again.
            stale_reuse = set()
            for obl_id, witnesses in sub_plan.witness_assignments.items():
                for op_id in witnesses & reuse_by_op.keys():
                    receipt = reuse_by_op[op_id]
                    life = min(receipt.lifespan, self.problem.obligations[obl_id].freshness_lifetime)
                    if (receipt.observation_time + life - self.problem.temporal.epsilon_skew + 1e-9
                            < sub_plan.dispatch_time + self.problem.temporal.delta_exec):
                        stale_reuse.add(op_id)
            if not stale_reuse:
                break
            for op_id in stale_reuse:
                del reuse_by_op[op_id]
                self.launched_ops.discard(op_id)
                self.completed_ops.discard(op_id)
                self.op_completion_times.pop(op_id, None)
            self.receipt_store = [r for r in self.receipt_store if r.operation_id not in stale_reuse]
            self.discarded_receipts_count += len(stale_reuse)

        elapsed_ms = (time.perf_counter() - repair_start) * 1000.0
        self.total_repair_time_ms += elapsed_ms

        # Step 6: Validate feasibility and budgets (Transaction Guard)
        if not sub_plan.is_feasible:
            self.trace.append(ExecutionTraceRecord(
                self.backend.current_time,
                "REPAIR_ABORTED_GUARD_VIOLATION",
                self.generation,
                {"reason": "Subplan unavailable", "status": sub_plan.status.value},
            ))
            return False
        if not self.ledger.can_reserve(sub_plan.total_cost, sub_plan.total_tokens, sub_plan.total_risk):
            return False

        # Step 7-8: Atomic Commit & Generation Advancement
        self.generation += 1
        for op_id in sub_plan.selected_operations:
            if op_id in reuse_by_op:
                continue
            op = self.problem.operations[op_id]
            if not self.ledger.reserve(op.cost, op.tokens, op.risk):
                # Budget exhaustion
                return False

        self.reused_receipts_count += len(sub_plan.selected_operations & reuse_by_op.keys())
        self.active_plan = sub_plan
        self.trace.append(ExecutionTraceRecord(
            self.backend.current_time,
            "REPAIR_COMMITTED",
            self.generation,
            {"new_dispatch": sub_plan.dispatch_time, "repair_ms": elapsed_ms},
        ))
        return True
