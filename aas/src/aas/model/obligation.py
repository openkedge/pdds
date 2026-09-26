"""Assurance Obligation representations."""
from __future__ import annotations
from enum import Enum
from pydantic import BaseModel, ConfigDict, Field, field_validator


class EvidencePolarity(str, Enum):
    AFFIRMATIVE = "AFFIRMATIVE"
    REFUTATIVE = "REFUTATIVE"


class QuorumRule(BaseModel):
    cardinality: int = Field(..., ge=1, description="Required witness count k_omega")
    polarity: EvidencePolarity = Field(default=EvidencePolarity.AFFIRMATIVE)

    model_config = ConfigDict(frozen=True)


class Obligation(BaseModel):
    id: str = Field(..., min_length=1)
    predicate: str = Field(..., min_length=1)
    accepted_evidence_classes: frozenset[str] = Field(..., min_length=1)
    quorum_cardinality: int = Field(default=1, ge=1)
    polarity: EvidencePolarity = Field(default=EvidencePolarity.AFFIRMATIVE)
    efd_threshold: int = Field(default=1, ge=1, description="Minimum epistemic diversity cut threshold kappa_E^min")
    freshness_lifetime: float = Field(..., gt=0.0, description="Maximum allowable evidence age Delta t_omega")

    @property
    def quorum(self) -> QuorumRule:
        return QuorumRule(cardinality=self.quorum_cardinality, polarity=self.polarity)

    model_config = ConfigDict(frozen=True)
