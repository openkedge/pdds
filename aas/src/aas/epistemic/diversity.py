"""Decision-rule-relative epistemic fault-domain cuts for m-of-q approval."""
from __future__ import annotations

import itertools
from typing import Iterable, Sequence

from pydantic import BaseModel, ConfigDict, Field


class EFDVerdict(BaseModel):
    is_valid: bool
    kappa_e: float = Field(..., description="Smallest fault coalition exposing a decisive quorum")
    required_threshold: int
    minimal_hitting_set: frozenset[str] | None = None
    violated_cut: frozenset[str] | None = None
    explanation: str

    model_config = ConfigDict(frozen=True)


def calculate_kappa_e(
    witness_exposure_sets: Sequence[frozenset[str]],
    fault_domain_universe: frozenset[str],
    quorum_cardinality: int,
) -> tuple[float, frozenset[str] | None]:
    """Return the smallest root set exposing any m-of-q decisive coalition.

    One implicit local root per witness completes the modeled fault basis. It
    ensures kappa_E <= m when at least m distinct witnesses are assigned.
    """
    if quorum_cardinality < 1:
        raise ValueError("quorum_cardinality must be positive")
    if len(witness_exposure_sets) < quorum_cardinality:
        return 0.0, frozenset()

    declared_roots = set(fault_domain_universe)
    for exposure in witness_exposure_sets:
        declared_roots.update(exposure)
    roots = set(declared_roots)
    exposures: list[frozenset[str]] = []
    for index, exposure in enumerate(witness_exposure_sets):
        local = f"__efd_local_{index}__"
        while local in roots:
            local += "_"
        roots.add(local)
        exposures.append(frozenset(exposure | {local}))

    # Prefer a declared root when it gives an equally small explanatory cut.
    root_list = sorted(declared_roots) + sorted(roots - declared_roots)
    for size in range(1, quorum_cardinality + 1):
        for coalition in itertools.combinations(root_list, size):
            candidate = frozenset(coalition)
            if sum(bool(candidate.intersection(exp)) for exp in exposures) >= quorum_cardinality:
                return float(size), candidate
    raise AssertionError("The completed local fault basis must contain a decisive cut")


def validate_efd_diversity(
    witness_ids: Iterable[str],
    exposure_map: dict[str, frozenset[str]],
    fault_domain_universe: frozenset[str],
    required_threshold: int,
    quorum_cardinality: int,
) -> EFDVerdict:
    """Check a declared witness portfolio against its m-of-q decision rule."""
    witnesses = sorted(set(witness_ids))
    exposures = [exposure_map.get(w) or fault_domain_universe for w in witnesses]
    kappa, minimum = calculate_kappa_e(exposures, fault_domain_universe, quorum_cardinality)
    valid = kappa >= required_threshold
    return EFDVerdict(
        is_valid=valid,
        kappa_e=kappa,
        required_threshold=required_threshold,
        minimal_hitting_set=minimum,
        violated_cut=None if valid else minimum,
        explanation=(
            f"Decision-rule EFD cut kappa_E = {kappa:g} for {quorum_cardinality}-of-{len(witnesses)} "
            f"witnesses; required at least {required_threshold}."
        ),
    )
