#!/usr/bin/env python3
"""Exact slot and weight checks plus numerical stress tests for the final draft."""

import argparse
from fractions import Fraction
from itertools import product
from math import ceil, exp, expm1, floor, log1p, sqrt
from random import Random

from verify_pass3 import effective_epochs
from verify_pass4 import ball_queries, dyadic_at_most, parameters, physical_gap, relaxed_gap


def slot_capacities(m, t):
    return [(t + m - i) // m for i in range(1, m + 1)]


def atom_weights(estimates, capacities, t):
    clipped = [max(Fraction(), min(limit, estimate))
               for estimate, limit in zip(estimates, capacities)]
    return [t - sum(clipped), *clipped]


def verify_capacities_and_weights(rng):
    prefixes = projections = fractional = full_support = 0
    for m in range(1, 33):
        exact_slots = [0] * m
        counts = [0] * m
        for t in range(513):
            if t:
                slot = (t - 1) % m
                exact_slots[slot] += 1
                counts[slot] += rng.randrange(2)
            caps = slot_capacities(m, t)
            assert caps == exact_slots
            assert sum(caps) == t
            assert all(0 <= count <= cap for count, cap in zip(counts, caps))
            assert effective_epochs(m, max(1, t)) == ((max(1, t) - 1) // m).bit_length()
            prefixes += 1
            if not t:
                continue
            raw = [Fraction(rng.randrange(-8, 8 * cap + 9), 8) for cap in caps]
            for estimates in (raw, counts, caps, [Fraction(cap, 2) for cap in caps]):
                weights = atom_weights(estimates, caps, t)
                assert sum(weights) == t and all(weight >= 0 for weight in weights)
                positive = [(i, weight) for i, weight in enumerate(weights) if weight > 0]
                assert 1 <= len(positive) <= m + 1
                assert sum(weight for _, weight in positive) == t
                kernel = [Fraction(1), *(Fraction(i + 1, i + 3) for i in range(m))]
                atomic_mass = sum(kernel[i] * weight for i, weight in positive)
                population_mass = t + sum((k - 1) * n for k, n in zip(kernel[1:], weights[1:]))
                assert atomic_mass == population_mass > 0
                for estimate, count, clipped in zip(estimates, counts, weights[1:]):
                    assert abs(clipped - count) <= abs(estimate - count)
                    projections += 1
                fractional += any(Fraction(weight).denominator > 1 for weight in weights)
                full_support += len(positive) == m + 1
            assert atom_weights(caps, caps, t)[0] == 0
    assert fractional and full_support
    return (f"{prefixes:,} exact prefix capacities, {projections:,} coordinate projections, "
            f"{fractional:,} fractional states, {full_support:,} full-support states")


def max_physical_gap(d, estimate, s_max):
    return physical_gap(d, estimate, min(s_max, sqrt(d * estimate)))


def verify_atomic_error(rng):
    cases = at_cutoff = 0
    max_relative = max_public = 0.0
    eta = 1 / 256
    grid = 2**24
    for m, dyadic_score in product((1, 2, 3, 8, 31, 128), (False, True)):
        rho = ceil(4 * log1p(m)) / 4 if dyadic_score else log1p(m)
        w, global_floor, b, A = parameters(m, rho)
        beta = dyadic_at_most(min(1 / 4, eta * b / (12 * A)))
        cutoff = max(m, ceil(2 * 3 * w / (eta * b)))
        for t in sorted({1, m, m + 1, 2 * m - 1, 17 * m + 1, cutoff - 1}):
            caps = slot_capacities(m, t)
            counts = [rng.randrange(cap + 1) for cap in caps]
            true_weights = [t - sum(counts), *counts]
            active_floor = b if t >= m else global_floor
            radius = Fraction(floor(3 * beta * t * grid / m), grid) if t > m else Fraction()
            for q in ball_queries(rng, m, rho):
                coeffs = [expm1(x) for x in q]
                kernel = [1.0, *map(exp, q)]
                raw = [count + (radius if coefficient >= 0 else -radius)
                       for count, coefficient in zip(counts, coeffs)]
                decoded_weights = atom_weights(raw, caps, t)
                assert sum(decoded_weights) == t
                d = sum(k * n for k, n in zip(kernel, true_weights))
                estimate = sum(k * n for k, n in zip(kernel, decoded_weights))
                assert min(d, estimate) >= t * active_floor - 1e-12 * t
                error = abs(estimate - d)
                assert error <= 3 * beta * t * (w - 1) + 1e-12 * t
                assert error <= 3 * beta * t * A + 1e-12 * t
                assert relaxed_gap(d, estimate) <= eta / 2 + 1e-12
                kernel_error = eta * active_floor / 4
                for direction in (-1, 1):
                    rounded = estimate + direction * kernel_error * sum(decoded_weights[1:])
                    assert rounded > 0
                    assert abs(rounded - d) / d <= eta / 2 + 1e-12
                    assert relaxed_gap(d, rounded) <= eta + 1e-12
                max_relative = max(max_relative, error / d)
                cases += 1
        for H in (0, 1, 3, 17):
            levels = ((max(m, ceil(2 * H * w / (eta * b))), b),
                      (max(1, ceil(2 * H * w * w / eta)), global_floor))
            for threshold, lower in levels:
                for t in (threshold, threshold + 1, threshold + 5 * m + 1):
                    caps = slot_capacities(m, t)
                    counts = [rng.randrange(cap + 1) for cap in caps]
                    weights = [t - sum(counts), *counts]
                    for q in ball_queries(rng, m, rho):
                        kernel = [1.0, *map(exp, q)]
                        d = sum(k * n for k, n in zip(kernel, weights))
                        s_max = H * max(kernel)
                        error = max_physical_gap(d, t, s_max)
                        assert min(d, t) >= lower * t - 1e-12 * t
                        assert error <= 2 * H * w / (lower * t) + 1e-12 <= eta + 2e-12
                        max_public = max(max_public, error)
                        at_cutoff += 1
    return (f"{cases:,} atomic ball/error checks, {at_cutoff:,} zero-key cutoff checks, "
            f"max relative mass error {max_relative:.8f}, max cutoff error {max_public:.8f}")


def verify_direct_epoch_choice():
    cases = 0
    for m, n0 in product((1, 2, 5, 13, 40), (1, 3, 20)):
        target = 16 * m * max(m, n0)
        for offset in (0, 1, 5, 27):
            for J in (1 << (target + offset), (1 << (target + offset)) + 1):
                integer_log_J = J.bit_length() - 1
                n = integer_log_J // (2 * m)
                excluded = (2 * n - 1).bit_length()
                eligible = J - excluded
                assert n >= max(3 * m, n0)
                assert 2 * excluded <= J
                assert (1 << (2 * m * n)) <= J
                assert 4 * eligible**2 >= J * (1 << (2 * m * n))
                assert n * n >= integer_log_J
                cases += 1
    return f"{cases} large-scale direct floor choices with exact integer checks"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=61021)
    args = parser.parse_args()
    rng = Random(args.seed)
    print(f"Final publication verification, seed {args.seed}")
    print(verify_capacities_and_weights(rng))
    print(verify_atomic_error(rng))
    print(verify_direct_epoch_choice())


if __name__ == "__main__":
    main()
