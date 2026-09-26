"""Phase 2 Runtime Interfaces and Abstract Contracts."""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Mapping, Sequence
from pydantic import BaseModel, Field, ConfigDict
from aas.model.operation import AssuranceOperation
from aas.model.obligation import Obligation
from aas.model.plan import Plan


class JobHandle(BaseModel):
    job_id: str
    operation_id: str
    generation: int = 0
    timeout: float

    model_config = ConfigDict(frozen=True)


class RuntimeEvent(BaseModel):
    event_type: str  # TERMINATION, REFUTATION, RECEIPT, TIMEOUT, RISK_SHIFT
    operation_id: str | None = None
    receipt_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: float = 0.0

    model_config = ConfigDict(frozen=True)


class AdmissionCertificate(BaseModel):
    certificate_id: str
    proposal_id: str
    manifest: dict[str, list[str]]
    state_version: str
    mint_timestamp: float
    expiration_timestamp: float
    signature: str

    model_config = ConfigDict(frozen=True)


class ExecutionDispatcherInterface(ABC):
    """Abstract interface for asynchronous worker pool dispatching operations."""

    @abstractmethod
    def launch(self, op: AssuranceOperation, generation: int) -> JobHandle:
        """Launch assurance operation with conservative timeout."""
        pass

    @abstractmethod
    def cancel(self, handle: JobHandle) -> None:
        """Cancel active operation."""
        pass

    @abstractmethod
    def cancel_all(self) -> None:
        """Cancel all in-flight operations."""
        pass

    @abstractmethod
    def poll_event(self, timeout: float | None = None) -> RuntimeEvent | None:
        """Await next execution event."""
        pass


class CACInterface(ABC):
    """Authoritative CAC evaluation and certificate mint interface."""

    @abstractmethod
    def discharge(
        self,
        obligations: Sequence[Obligation],
        manifest: Mapping[str, Sequence[str]],
        state_snapshot: Any,
    ) -> bool:
        """Evaluate whether collected evidence satisfies CAC admission predicates."""
        pass

    @abstractmethod
    def mint_certificate(
        self,
        proposal_id: str,
        state_snapshot: Any,
        manifest: Mapping[str, Sequence[str]],
    ) -> AdmissionCertificate:
        """Mint authoritative cryptographic admission certificate."""
        pass


class ReplanningMonitorInterface(ABC):
    """Closed-loop replanning monitor interface for adaptive repair."""

    @abstractmethod
    def on_receipt_or_fault(self, event: RuntimeEvent, current_plan: Plan) -> Plan | None:
        """Handle runtime telemetry receipt, timeout, or state shift, returning revised plan DAG."""
        pass
