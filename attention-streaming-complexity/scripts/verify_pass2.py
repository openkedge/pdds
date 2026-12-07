#!/usr/bin/env python3
"""Deterministic numerical checks for CAST Paper II. Python standard library only."""

import argparse
from fractions import Fraction
from itertools import combinations_with_replacement, product
from math import ceil, exp, log, sqrt
from random import Random


def ratio(mass, suffix):
    return suffix / (mass + suffix)


def gap(mass, other_mass, suffix):
    return 2 * abs(ratio(mass, suffix) - ratio(other_mass, suffix))


def attainable_masses(weights, horizon):
    return sorted(
        {
            sum(keys, Fraction())
            for length in range(horizon + 1)
            for keys in combinations_with_replacement(weights, length)
        }
    )


def bracketing_masses(masses, target_squared):
    below = [s for s in masses if s * s <= target_squared]
    above = [s for s in masses if s * s >= target_squared]
    return ([below[-1]] if below else []) + ([above[0]] if above else [])


def verify_geometry(rng):
    for _ in range(250):
        weights = [Fraction(rng.randint(1, 30), 7) for _ in range(4)]
        horizon = rng.randrange(7)
        masses = attainable_masses(weights, horizon)
        mass, other = (Fraction(rng.randint(1, 60), 7) for _ in range(2))
        distance = max(gap(mass, other, s) for s in masses)
        bracket = bracketing_masses(masses, mass * other)
        assert distance == max(gap(mass, other, s) for s in bracket)

        maximum = horizon * max(weights)
        if maximum * maximum <= mass * other:
            assert distance == gap(mass, other, maximum)
        optimum = sqrt(mass * other)
        if max(weights) <= optimum <= maximum and mass != other:
            rounded = ceil(optimum / max(weights)) * max(weights)
            assert rounded in masses
            assert float(gap(mass, other, rounded)) + 1e-14 >= 8 / 9 * gap(
                float(mass), float(other), optimum
            )

    assert gap(Fraction(4), Fraction(8), Fraction(1)) == Fraction(8, 45)
    assert gap(Fraction(4), Fraction(8), Fraction(2)) == Fraction(4, 15)

    radius_cases = 0
    for m, rounds, weight, horizon in product((1, 3, 9), (7, 12), (2, 8), (1, 2, 5)):
        lower = Fraction(m * rounds)
        upper = lower + (weight - 1) * rounds
        suffix = Fraction(horizon * weight)
        if suffix > lower:
            continue
        midpoint_ratio = (ratio(lower, suffix) + ratio(upper, suffix)) / 2
        center = suffix * (1 / midpoint_ratio - 1)
        diameter = gap(lower, upper, suffix)
        assert gap(lower, center, suffix) == gap(center, upper, suffix) == diameter / 2
        radius_cases += 1
    return f"250 exhaustive suffix optimizations, {radius_cases} exact public radii"


def verify_saturation(rng):
    cases = 0
    for horizon, weight, tolerance in product((1, 3), (2, 4, 16), (Fraction(1, 8), Fraction(1, 32))):
        m, rounds = 4, 530
        maximum = horizon * weight
        masses = attainable_masses([Fraction(1), Fraction(weight)], horizon)
        cap_mass = 2 * maximum / tolerance
        cap = min(rounds, ceil(cap_mass / (weight - 1)))
        true_counts = [0] * m
        saved_counts = [0] * m
        dynamic_counts = [0] * m
        for time in range(1, m * rounds + 1):
            i = (time - 1) % m
            bit = int(rng.random() < 0.8)
            true_counts[i] += bit
            saved_counts[i] = min(cap, saved_counts[i] + bit)
            dynamic_cap = min(rounds, max(0, ceil((cap_mass - time) / (weight - 1))))
            dynamic_counts[i] += bit
            dynamic_counts = [min(dynamic_cap, count) for count in dynamic_counts]

            for actual, saved, dynamic in zip(true_counts, saved_counts, dynamic_counts):
                assert saved == min(actual, cap)
                assert dynamic == min(actual, dynamic_cap)
                true_mass = Fraction(time + (weight - 1) * actual)
                for baseline, count in (
                    (time, saved),
                    (time, dynamic),
                    (min(time, ceil(cap_mass)), saved),
                ):
                    estimate = Fraction(baseline + (weight - 1) * count)
                    for suffix in bracketing_masses(masses, true_mass * estimate):
                        assert gap(true_mass, estimate, suffix) <= tolerance
                cases += 1

    for _ in range(120):
        weights = [Fraction(rng.randint(2, 20), 8) for _ in range(6)]
        horizon, tolerance = rng.randint(1, 5), Fraction(1, 8)
        spacing = tolerance * min(weights) / 8
        cap = ceil(4 * horizon * max(weights) / (tolerance * spacing))
        mass, register = Fraction(), 0
        for token in rng.choices(weights, k=200):
            mass += token
            register = min(cap, register + ((token - spacing) // spacing))
            estimate = register * spacing
            assert estimate > 0
            maximum = horizon * max(weights)
            if maximum * maximum <= mass * estimate:
                worst = gap(mass, estimate, maximum)
            else:
                worst = gap(float(mass), float(estimate), sqrt(mass * estimate))
            assert worst <= float(tolerance) + 1e-14
    return f"{cases} population-prefix cases and 24,000 positive lattice updates"


def inverse(matrix):
    size = len(matrix)
    rows = [[*row, *(float(i == j) for j in range(size))] for i, row in enumerate(matrix)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda i: abs(rows[i][col]))
        rows[col], rows[pivot] = rows[pivot], rows[col]
        divisor = rows[col][col]
        rows[col] = [value / divisor for value in rows[col]]
        for i in range(size):
            if i != col:
                multiplier = rows[i][col]
                rows[i] = [value - multiplier * v for value, v in zip(rows[i], rows[col])]
    return [row[size:] for row in rows]


def verify_inversion(rng):
    for m in (1, 3, 6):
        active = 4 * m
        weight = Fraction(17 * m)
        time = m * 8 * active
        tolerance = Fraction(1, 256)
        suffix = weight * ceil(96 * tolerance * active)
        upper = time + (weight - 1) * active
        assert time <= weight * active
        for count in range(active + 1):
            true_mass = time + (weight - 1) * count
            for noise in (-tolerance, tolerance):
                observed = ratio(true_mass, suffix) + noise
                clipped = max(ratio(upper, suffix), min(ratio(time, suffix), observed))
                estimate = (suffix * (1 / clipped - 1) - time) / (weight - 1)
                assert abs(estimate - count) <= Fraction(3, 16) * active

    m, dimension, coherence = 6, 64, 0.5
    while True:
        keys = [tuple(rng.choice((-1, 1)) for _ in range(dimension)) for _ in range(m)]
        correlations = [[sum(x * y for x, y in zip(a, b)) / dimension for b in keys] for a in keys]
        off_diagonal = [correlations[i][j] for i in range(m) for j in range(i)]
        if min(off_diagonal) < 0 and max(map(abs, off_diagonal)) <= coherence:
            break
    rho = log(8 * m) / (1 - coherence)
    weight = exp(rho)
    tolerance = 1 / 256
    active = 3 * m
    rounds = 17 * active
    time, suffix = m * rounds, 8 * weight
    matrix = [[exp(rho * entry) - 1 for entry in row] for row in correlations]
    low = [time + active * sum(min(0, a) for a in row) for row in matrix]
    high = [time + active * sum(max(0, a) for a in row) for row in matrix]
    assert min(low) < time
    assert min(low) >= time * exp(-rho)
    assert time <= weight * active and suffix / weight >= 96 * tolerance * active
    assert all(
        abs(row[i]) - sum(abs(a) for j, a in enumerate(row) if j != i) >= 3 * weight / 4
        for i, row in enumerate(matrix)
    )
    left_inverse = inverse(matrix)
    assert max(sum(map(abs, row)) for row in left_inverse) <= 4 / (3 * weight)
    sensitivities = [(bound + suffix) ** 2 / suffix for bound in high]
    norm_bound = max(sum(abs(a) * b for a, b in zip(row, sensitivities)) for row in left_inverse)

    def observe(counts):
        return [time + sum(a * b for a, b in zip(row, counts)) for row in matrix]

    corner_masses = list(map(observe, product((0, active), repeat=m)))
    for i in range(m):
        assert abs(min(row[i] for row in corner_masses) - low[i]) < 1e-8
        assert abs(max(row[i] for row in corner_masses) - high[i]) < 1e-8
    for _ in range(500):
        counts = [rng.randrange(active + 1) for _ in range(m)]
        estimated = []
        for mass, lower, upper in zip(observe(counts), low, high):
            observed = ratio(mass, suffix) + rng.uniform(-tolerance, tolerance)
            clipped = max(ratio(upper, suffix), min(ratio(lower, suffix), observed))
            estimated.append(suffix * (1 / clipped - 1) - time)
        recovered = [sum(a * b for a, b in zip(row, estimated)) for row in left_inverse]
        error = max(abs(a - b) for a, b in zip(counts, recovered))
        assert error <= tolerance * norm_bound + 1e-9
        assert error <= 16 * tolerance * active**2 / 8 + 1e-9
        assert error < active / 3
    return "86 exact orthogonal recoveries, 64 signed-code corners, 500 row-scaled recoveries"


def epoch_trial(rng, pattern):
    m, horizon = 3, 16_411
    grid, delta, weight = 8, 0.2, 4
    epochs = horizon.bit_length()
    sample_budget = ceil(4 * grid**2 * log(2 * m * epochs / delta))
    dyadic_budget = 1 << (sample_budget - 1).bit_length()
    true = [0] * m
    grid_old = [0] * m
    sample = [0] * m
    raw = [0] * m
    baseline = [0] * m
    max_field = 0
    drift_good = True
    prefix_good = True
    crossed_cap = False

    for time in range(1, m * horizon):
        slot = (time - 1) % m
        completed_rounds = (time - 1) // m
        if completed_rounds == 0:
            true[slot] = int(slot % 2 == 0)
            grid_old[slot] = grid * true[slot]
            if slot + 1 == m:
                baseline = true[:]
            continue

        start = 1 << (completed_rounds.bit_length() - 1)
        rate_denominator = max(1, start // dyadic_budget)
        cap = min(start, ceil(2 * start / rate_denominator))
        if pattern == "all-positive" or pattern == "forced-coins":
            bit = 1
        elif pattern == "adaptive":
            previous_estimate = start * grid_old[slot] + grid * rate_denominator * sample[slot]
            bit = int(previous_estimate < grid * (true[slot] + 2))
        else:
            bit = rng.randrange(2)
        retained = bit and (pattern == "forced-coins" or rng.randrange(rate_denominator) == 0)
        true[slot] += bit
        raw[slot] += retained
        sample[slot] = min(cap, sample[slot] + retained)
        assert 0 <= sample[slot] <= 4 * sample_budget + 1
        assert sample[slot] == min(cap, raw[slot])
        crossed_cap |= raw[slot] > cap
        max_field = max(max_field, sample[slot])
        error = abs(rate_denominator * raw[slot] - (true[slot] - baseline[slot]))
        drift_good &= error * grid <= start

        for i in range(m):
            estimate_scaled = start * grid_old[i] + grid * rate_denominator * sample[i]
            estimate_scaled = max(0, min(grid * ((time + m - 1) // m), estimate_scaled))
            prefix_good &= abs(estimate_scaled - grid * true[i]) <= 3 * start
            actual_mass = time + (weight - 1) * true[i]
            approx_mass = time + (weight - 1) * estimate_scaled / grid
            assert approx_mass > 0
            if drift_good:
                assert 2 * abs(actual_mass - approx_mass) / actual_mass <= 6 / grid

        if time == 2 * start * m:
            for i in range(m):
                numerator = start * grid_old[i] + grid * rate_denominator * sample[i]
                grid_old[i] = min(grid, (numerator + start) // (2 * start))
            baseline = true[:]
            raw = [0] * m
            sample = [0] * m
            if drift_good:
                assert all(abs(2 * start * a - grid * n) <= 4 * start for a, n in zip(grid_old, true))

    if pattern == "forced-coins":
        assert crossed_cap and not drift_good
    if drift_good:
        assert prefix_good and not crossed_cap
    return f"{pattern}: joint test event={drift_good}, largest sample count={max_field}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=9065)
    args = parser.parse_args()
    rng = Random(args.seed)
    print(verify_geometry(rng))
    print(verify_saturation(rng))
    print(verify_inversion(rng))
    for pattern in ("random", "all-positive", "adaptive", "forced-coins"):
        print(epoch_trial(rng, pattern))


if __name__ == "__main__":
    main()
