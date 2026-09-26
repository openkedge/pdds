"""Assurance Operation representation."""
from __future__ import annotations
from pydantic import BaseModel, ConfigDict, Field, model_validator


class AssuranceOperation(BaseModel):
    id: str = Field(..., min_length=1)
    cost: float = Field(default=0.0, ge=0.0, description="Direct financial cost c(a)")
    nominal_latency: float = Field(..., gt=0.0, description="Nominal execution latency ell(a)")
    conservative_latency: float = Field(..., gt=0.0, description="Conservative upper bound latency ell_hat(a)")
    tokens: int = Field(default=0, ge=0, description="Cognitive reasoning tokens consumed tok(a)")
    coverage: frozenset[tuple[str, str]] = Field(
        default_factory=frozenset,
        description="Modeled potential coverage pairs (obligation_id, evidence_class)"
    )
    evidence_lifetime: float = Field(..., gt=0.0, description="Intrinsic physical lifespan Delta t(a)")
    prerequisites: frozenset[str] = Field(
        default_factory=frozenset,
        description="Prerequisite operations Pre(a) that must terminate before a starts"
    )
    exposure_set: frozenset[str] | None = Field(
        default=None,
        description="Epistemic exposure set X(a). If None, defaults to universal fault domain."
    )
    risk: float = Field(default=0.0, ge=0.0, description="Operational risk perturbation ||rho(a)||")
    is_consequential: bool = Field(default=False, description="Whether rho(a) >= tau_Pi requires recursive admission")

    @model_validator(mode="after")
    def validate_latency(self) -> AssuranceOperation:
        if self.conservative_latency < self.nominal_latency:
            raise ValueError(
                f"Operation {self.id}: conservative latency ({self.conservative_latency}) "
                f"must be >= nominal latency ({self.nominal_latency})"
            )
        return self

    model_config = ConfigDict(frozen=True)
