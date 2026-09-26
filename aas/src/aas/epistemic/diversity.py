"""EFD Diversity evaluation via Minimum Hitting Set."""
from __future__ import annotations
import itertools
from typing import Iterable, Sequence
from pydantic import BaseModel, ConfigDict, Field


class EFDVerdict(BaseModel):
    is_valid: bool
    kappa_e: float = Field(..., description="Cardinality of minimum hitting set kappa_E")
    required_threshold: int
    minimal_hitting_set: frozenset[str] | None = None
    violated_cut: frozenset[str] | None = None
    explanation: str

    model_config = ConfigDict(frozen=True)


def calculate_kappa_e(
    witness_exposure_sets: Sequence[frozenset[str]],
    fault_domain_universe: frozenset[str],
) -> tuple[float, frozenset[str] | None]:
    """Compute kappa_E(W) = min {|C| : C subseteq F and forall a in W, X(a) cap C != emptyset}.

    Returns (kappa_e_value, minimal_hitting_set).
    If witness set is empty, returns (0, frozenset()).
    """
    if not witness_exposure_sets:
        return 0.0, frozenset()

    # If any witness has empty exposure in universe, it cannot be hit
    for exp in witness_exposure_sets:
        if not exp.intersection(fault_domain_universe):
            # An unhittable witness means no finite subset of F can hit all witnesses
            return float("inf"), None

    u_list = sorted(list(fault_domain_universe))
    max_k = min(len(u_list), len(witness_exposure_sets))

    for size in range(1, max_k + 1):
        for candidate_comb in itertools.combinations(u_list, size):
            cand_set = frozenset(candidate_comb)
            # Check if cand_set intersects every witness exposure set
            if all(bool(cand_set.intersection(exp)) for exp in witness_exposure_sets):
                return float(size), cand_set

    # If even full universe cannot hit all (should not happen if all have non-empty intersection)
    all_u = frozenset(u_list)
    if all(bool(all_u.intersection(exp)) for exp in witness_exposure_sets):
        return float(len(u_list)), all_u
    return float("inf"), None


def validate_efd_diversity(
    witness_ids: Iterable[str],
    exposure_map: dict[str, frozenset[str]],
    fault_domain_universe: frozenset[str],
    required_threshold: int,
) -> EFDVerdict:
    """Validate whether candidate witness set satisfies kappa_E(W) >= required_threshold."""
    w_list = list(witness_ids)
    if not w_list:
        return EFDVerdict(
            is_valid=False,
            kappa_e=0.0,
            required_threshold=required_threshold,
            minimal_hitting_set=frozenset(),
            violated_cut=frozenset(),
            explanation="Witness set is empty: kappa_E = 0 < required threshold.",
        )

    # Resolve exposure sets; conservative principle: empty/unknown defaults to universe
    w_exposures: list[frozenset[str]] = []
    for wid in w_list:
        exp = exposure_map.get(wid)
        if exp is None or len(exp) == 0:
            exp = fault_domain_universe
        w_exposures.append(exp)

    # Check for any hitting set of size < required_threshold
    u_list = sorted(list(fault_domain_universe))
    for size in range(1, required_threshold):
        for candidate_comb in itertools.combinations(u_list, size):
            cand_set = frozenset(candidate_comb)
            if all(bool(cand_set.intersection(exp)) for exp in w_exposures):
                # Found a fault coalition of size < required_threshold that hits all witnesses!
                return EFDVerdict(
                    is_valid=False,
                    kappa_e=float(size),
                    required_threshold=required_threshold,
                    minimal_hitting_set=cand_set,
                    violated_cut=cand_set,
                    explanation=(
                        f"Violated EFD diversity: fault coalition {sorted(cand_set)} of size {size} "
                        f"corrupts all witnesses {w_list} (requires kappa_E >= {required_threshold})."
                    ),
                )

    # Compute actual kappa_E
    k_val, min_hit = calculate_kappa_e(w_exposures, fault_domain_universe)
    is_valid = k_val >= required_threshold

    return EFDVerdict(
        is_valid=is_valid,
        kappa_e=k_val,
        required_threshold=required_threshold,
        minimal_hitting_set=min_hit,
        violated_cut=None,
        explanation=f"EFD diversity satisfied: kappa_E = {k_val} >= {required_threshold}."
        if is_valid
        else f"EFD diversity violated: kappa_E = {k_val} < {required_threshold}.",
    )
