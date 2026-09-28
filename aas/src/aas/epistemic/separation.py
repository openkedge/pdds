"""EFD cut generation for Integer Linear Programming."""
from __future__ import annotations
import itertools
from typing import Iterable, Sequence


def generate_efd_cuts_for_obligation(
    fault_domain_universe: frozenset[str],
    threshold: int,
) -> list[frozenset[str]]:
    """Generate all potential fault coalitions C subseteq F with |C| < threshold."""
    cuts: list[frozenset[str]] = []
    u_list = sorted(list(fault_domain_universe))
    for size in range(1, threshold):
        for comb in itertools.combinations(u_list, size):
            cuts.append(frozenset(comb))
    return cuts


def find_violated_efd_cuts(
    assigned_witnesses: Iterable[str],
    exposure_map: dict[str, frozenset[str]],
    fault_domain_universe: frozenset[str],
    threshold: int,
    quorum_cardinality: int,
) -> list[frozenset[str]]:
    """Find cuts below threshold exposing a decisive m-of-q coalition."""
    violated: list[frozenset[str]] = []
    w_list = sorted(set(assigned_witnesses))
    if not w_list:
        return []

    w_exposures = [
        exposure_map.get(w, fault_domain_universe) or fault_domain_universe
        for w in w_list
    ]

    candidate_cuts = generate_efd_cuts_for_obligation(fault_domain_universe, threshold)
    for cut in candidate_cuts:
        if sum(bool(cut.intersection(exp)) for exp in w_exposures) >= quorum_cardinality:
            violated.append(cut)
    return violated
