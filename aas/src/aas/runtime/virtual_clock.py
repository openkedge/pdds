"""Virtual-Clock Discrete-Event Execution Backend."""
from __future__ import annotations
import heapq
import random
import math
from typing import Any, Mapping
from pydantic import BaseModel, Field, ConfigDict
from aas.model import AssuranceOperation
from aas.runtime.interfaces import RuntimeEvent, JobHandle


class EvidenceReceipt(BaseModel):
    receipt_id: str
    operation_id: str
    evidence_class: str
    observation_time: float
    emission_time: float
    lifespan: float
    state_version: str = "v1"
    exposure_set: frozenset[str] = Field(default_factory=frozenset)
    payload: dict[str, Any] = Field(default_factory=dict)
    is_refutation: bool = False

    model_config = ConfigDict(frozen=True)


class VirtualEvent:
    def __init__(self, timestamp: float, priority: int, event_type: str, data: Any):
        self.timestamp = timestamp
        self.priority = priority
        self.event_type = event_type
        self.data = data

    def __lt__(self, other: VirtualEvent) -> bool:
        if abs(self.timestamp - other.timestamp) > 1e-9:
            return self.timestamp < other.timestamp
        return self.priority < other.priority


class VirtualExecutionBackend:
    """Deterministic virtual-clock discrete-event execution environment."""

    def __init__(
        self,
        seed: int = 42,
        lognormal_sigma: float = 0.35,
        default_state_version: str = "v1",
        latency_draws: Mapping[str, float] | None = None,
    ):
        self.rng = random.Random(seed)
        self.sigma = lognormal_sigma
        self.current_time = 0.0
        self.state_version = default_state_version
        self.latency_draws = latency_draws

        self.event_queue: list[VirtualEvent] = []
        self.active_jobs: dict[str, JobHandle] = {}
        self.job_ops: dict[str, AssuranceOperation] = {}
        self.completed_receipts: list[EvidenceReceipt] = []

        # Injected faults: set of op_ids that should fail or time out
        self.injected_timeouts: set[str] = set()
        self.injected_failures: set[str] = set()
        self.injected_refutations: set[str] = set()

    def schedule_event(self, timestamp: float, event_type: str, data: Any, priority: int = 10) -> None:
        heapq.heappush(self.event_queue, VirtualEvent(timestamp, priority, event_type, data))

    def launch_operation(
        self,
        op: AssuranceOperation,
        generation: int,
        target_obligation_ids: list[str] | None = None,
    ) -> JobHandle:
        """Launch operation, sampling stochastic latency and queuing completion event."""
        job_id = f"job_{op.id}_g{generation}_{self.current_time:.4f}"
        handle = JobHandle(
            job_id=job_id,
            operation_id=op.id,
            generation=generation,
            timeout=op.conservative_latency,
        )
        self.active_jobs[job_id] = handle
        self.job_ops[job_id] = op

        if op.id in self.injected_timeouts:
            # Event happens after timeout
            completion_delay = op.conservative_latency + 1.0
            is_timeout = True
        else:
            # Sample log-normal latency
            # mu = ln(nominal)
            mu = math.log(max(op.nominal_latency, 1e-3))
            raw_lat = (self.latency_draws[op.id] if self.latency_draws is not None and op.id in self.latency_draws
                       else self.rng.lognormvariate(mu, self.sigma))
            # Bound actual latency between 0.8 * nominal and conservative_latency
            completion_delay = min(max(raw_lat, 0.8 * op.nominal_latency), op.conservative_latency)
            is_timeout = False

        comp_time = self.current_time + completion_delay
        # In conservative model, observation happens at start or near start
        obs_time = self.current_time

        receipts: list[EvidenceReceipt] = []
        is_refutation = op.id in self.injected_refutations
        is_failure = op.id in self.injected_failures

        if not is_failure and not is_timeout:
            # Create receipts for covered claims
            for obl_id, ev_cls in op.coverage:
                if target_obligation_ids is None or obl_id in target_obligation_ids:
                    rcpt = EvidenceReceipt(
                        receipt_id=f"rcpt_{op.id}_{obl_id}_{self.current_time:.3f}",
                        operation_id=op.id,
                        evidence_class=ev_cls,
                        observation_time=obs_time,
                        emission_time=comp_time,
                        lifespan=op.evidence_lifetime,
                        state_version=self.state_version,
                        exposure_set=op.exposure_set or frozenset(),
                        payload={"metric": "ok", "latency": completion_delay},
                        is_refutation=is_refutation,
                    )
                    receipts.append(rcpt)

        event_data = {
            "job_id": job_id,
            "operation_id": op.id,
            "generation": generation,
            "receipts": receipts,
            "is_timeout": is_timeout,
            "is_failure": is_failure,
            "is_refutation": is_refutation,
        }

        # Queue completion
        self.schedule_event(comp_time, "JOB_COMPLETION", event_data, priority=1)

        # Queue timeout watchdog (triggers only if conservative latency strictly exceeded)
        timeout_time = self.current_time + op.conservative_latency + 1e-4
        self.schedule_event(timeout_time, "JOB_TIMEOUT_WATCHDOG", {"job_id": job_id}, priority=10)

        return handle

    def cancel_job(self, handle: JobHandle) -> None:
        if handle.job_id in self.active_jobs:
            del self.active_jobs[handle.job_id]

    def cancel_all(self) -> None:
        self.active_jobs.clear()

    def advance_to_next_event(self) -> RuntimeEvent | None:
        """Advance virtual clock to next event in queue and return RuntimeEvent."""
        while self.event_queue:
            ve = heapq.heappop(self.event_queue)
            self.current_time = ve.timestamp

            if ve.event_type == "JOB_TIMEOUT_WATCHDOG":
                job_id = ve.data["job_id"]
                if job_id in self.active_jobs:
                    handle = self.active_jobs.pop(job_id)
                    return RuntimeEvent(
                        event_type="TIMEOUT",
                        operation_id=handle.operation_id,
                        payload={"job_id": job_id, "generation": handle.generation},
                        timestamp=self.current_time,
                    )

            elif ve.event_type == "JOB_COMPLETION":
                job_id = ve.data["job_id"]
                if job_id in self.active_jobs:
                    handle = self.active_jobs.pop(job_id)
                    if ve.data["is_failure"]:
                        return RuntimeEvent(
                            event_type="FAILED",
                            operation_id=handle.operation_id,
                            payload={"job_id": job_id, "generation": handle.generation, "reason": "Software fault"},
                            timestamp=self.current_time,
                        )
                    if ve.data["is_refutation"]:
                        return RuntimeEvent(
                            event_type="REFUTATION",
                            operation_id=handle.operation_id,
                            payload={"job_id": job_id, "receipts": ve.data["receipts"]},
                            timestamp=self.current_time,
                        )
                    if not ve.data["is_timeout"]:
                        for r in ve.data["receipts"]:
                            self.completed_receipts.append(r)
                        return RuntimeEvent(
                            event_type="COMPLETED",
                            operation_id=handle.operation_id,
                            payload={"job_id": job_id, "generation": handle.generation, "receipts": ve.data["receipts"]},
                            timestamp=self.current_time,
                        )

            elif ve.event_type == "ENVIRONMENT_MUTATION":
                # External state version change or risk escalation
                self.state_version = ve.data.get("new_version", self.state_version)
                return RuntimeEvent(
                    event_type="STATE_SHIFT",
                    payload=ve.data,
                    timestamp=self.current_time,
                )

        return None
