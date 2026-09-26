"""Unit tests for Epistemic Fault Domain (EFD) diversity and cuts."""
from aas.epistemic import calculate_kappa_e, validate_efd_diversity


def test_single_witness_kappa_e():
    universe = frozenset(["f1", "f2", "f3"])
    w_exp = [frozenset(["f1"])]
    k, min_hit = calculate_kappa_e(w_exp, universe)
    assert k == 1.0
    assert min_hit == frozenset(["f1"])


def test_independent_witnesses():
    universe = frozenset(["f1", "f2", "f3"])
    # Two independent witnesses
    w_exp = [frozenset(["f1"]), frozenset(["f2"])]
    k, min_hit = calculate_kappa_e(w_exp, universe)
    # Hitting set must contain both f1 and f2 to hit both
    assert k == 2.0
    assert min_hit == frozenset(["f1", "f2"])


def test_correlated_witnesses_fail_diversity():
    universe = frozenset(["f_proxy", "f_db1", "f_db2"])
    # Both witnesses share common proxy
    exposure_map = {
        "v1": frozenset(["f_proxy", "f_db1"]),
        "v2": frozenset(["f_proxy", "f_db2"]),
    }
    verdict = validate_efd_diversity(
        witness_ids=["v1", "v2"],
        exposure_map=exposure_map,
        fault_domain_universe=universe,
        required_threshold=2,
    )
    assert not verdict.is_valid
    assert verdict.kappa_e == 1.0
    assert verdict.violated_cut == frozenset(["f_proxy"])


def test_conservative_exposure_default():
    universe = frozenset(["f1", "f2", "f3"])
    # v_unknown has no exposure metadata (None), so defaults to universe
    # v_known has exposure {f1}
    exposure_map = {
        "v_known": frozenset(["f1"]),
        "v_unknown": frozenset(),  # empty implies unknown
    }
    verdict = validate_efd_diversity(
        witness_ids=["v_known", "v_unknown"],
        exposure_map=exposure_map,
        fault_domain_universe=universe,
        required_threshold=2,
    )
    # Since v_unknown defaults to universe {f1, f2, f3}, fault cut {f1} hits BOTH!
    # Therefore kappa_E is 1, not 2!
    assert not verdict.is_valid
    assert verdict.kappa_e == 1.0
    assert verdict.violated_cut == frozenset(["f1"])
