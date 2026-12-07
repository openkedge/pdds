#!/usr/bin/env python3
"""Reproducible finite-horizon checks for CAST Paper II. Standard library only."""

import argparse
from fractions import Fraction as Q
from itertools import product
from math import ceil, exp, log, sqrt
from random import Random

from verify_pass2 import attainable_masses, gap, ratio


def inputs(m, n):
    alphabet = tuple(product((0, 1), repeat=m))
    for word in product(alphabet, repeat=n):
        yield word, tuple(map(sum, zip(*word)))


def best_output(assigned_counts, n):
    # An optimal output can be chosen at a left endpoint of a covered box.
    choices = [sorted(set(column)) for column in zip(*assigned_counts)]
    return max(
        (sum(all(0 <= (x - y) * 3 <= 2 * n for x, y in zip(counts, corner))
             for counts in assigned_counts)
         for corner in product(*choices)),
        default=0,
    )


def verify_branching_programs():
    reports = []
    for m, n, width in ((1, 3, 1), (1, 4, 2), (2, 3, 1)):
        words = list(inputs(m, n))
        alphabet_size = 2**m
        encoded = [
            (tuple(sum(bit << i for i, bit in enumerate(symbol)) for symbol in word), counts)
            for word, counts in words
        ]
        maps = tuple(product(range(width), repeat=width * alphabet_size))
        first_maps = tuple(product(range(width), repeat=alphabet_size))
        best_success = 0
        programs = 0
        for first in first_maps:
            for transitions in product(maps, repeat=n - 1):
                buckets = [[] for _ in range(width)]
                for word, counts in encoded:
                    state = first[word[0]]
                    for rule, symbol in zip(transitions, word[1:]):
                        state = rule[state * alphabet_size + symbol]
                    buckets[state].append(counts)
                best_success = max(
                    best_success, sum(best_output(bucket, n) for bucket in buckets)
                )
                programs += 1
        expected_failures = {(1, 3, 1): 1, (1, 4, 2): 1, (2, 3, 1): 15}
        failures = len(words) - best_success
        assert failures == expected_failures[m, n, width], (m, n, width, failures)
        reports.append(f"m={m}, n={n}, width={width}: {programs:,} programs, "
                       f"minimum failures {failures}/{len(words)}")
    return reports


def verify_conditional_failures():
    draws = [tuple(symbol[0] for symbol in word) for word, _ in inputs(1, 3)]
    successes = 0
    for epochs in product(draws, repeat=4):
        previous_bit = 1
        all_good = True
        for word in epochs:
            # Past data changes which single count the epoch decoder outputs.
            all_good &= abs(sum(word) - previous_bit) <= 1
            previous_bit = word[-1]
        successes += all_good
    conditional = [sum(abs(sum(word) - bit) <= 1 for word in draws) for bit in (0, 1)]
    assert conditional == [4, 7]
    observed = Q(successes, len(draws)**4)
    assert observed < Q(7, 8)**4
    return f"4,096 four-epoch paths, joint success {observed} <= {(Q(7, 8)**4)}"


def physical_response(mass, mean, suffix_mass, value):
    return (mass * mean + suffix_mass * value) / (mass + suffix_mass)


def verify_embedding(rng):
    eta = Q(1, 256)
    coordinates = 0
    worst_endpoint = 0
    worst_count = 0
    for m in (1, 2, 3, 16, 128):
        n = 3 * m
        words = list(inputs(m, n)) if m == 1 else [
            (word, tuple(map(sum, zip(*word))))
            for word in (tuple(tuple(rng.randrange(2) for _ in range(m)) for _ in range(n))
                         for _ in range(5))
        ]
        score = ceil(4 * log(m + 1)) / 4
        assert log(m + 1) <= score <= log(m + 1) + 0.25
        # Check the model weight and a rational proxy for the exponential
        # of the public dyadic score.
        for weight in (Q(m + 1), Q.from_float(exp(score))):
            a = weight - 1
            assert a >= m and (2*m + 2*a + weight)**2 <= 25*a*weight
            for R in (2*n, 2*n + 1, 3*n - 1, 8*n + 1):
                repeats = R // n
                assert repeats * n >= Q(R, 2)
                suffix_keys = (1,) * R
                suffix_mass = sum((weight if key else 1 for key in suffix_keys), Q())
                assert len(suffix_keys) == R and suffix_mass == weight * R
                time, upper = 2*m*R, 2*(m + a)*R
                for word, counts in words:
                    embedded = tuple(bit_vector for bit_vector in word for _ in range(repeats))
                    padded = embedded + ((0,)*m,) * (R - len(embedded))
                    assert len(padded) == R
                    for count, new_count in zip(counts, map(sum, zip(*padded))):
                        assert new_count == repeats * count
                        old_count = rng.randrange(R + 1)
                        total_count = old_count + new_count
                        mass = time + a * total_count
                        assert time <= mass <= upper
                        for noise in (-eta/4, eta/4):
                            # Opposite-value endpoint tests permit this nonconstant
                            # decoded mean and recover only the decoded mass ratio.
                            estimated_ratio = ratio(mass, suffix_mass) + noise
                            estimated_mass = suffix_mass * (1 / estimated_ratio - 1)
                            left, right = (
                                physical_response(estimated_mass, 1 - eta/4, suffix_mass, sign)
                                for sign in (1, -1)
                            )
                            for sign, decoded in ((1, left), (-1, right)):
                                assert abs(decoded - physical_response(mass, 1, suffix_mass, sign)) <= eta
                            observed = (left - right) / 2
                            assert observed == estimated_ratio
                        # Stress the full ratio error budget, including clipping.
                        for noise in (-eta, eta):
                            shifted = ratio(mass, suffix_mass) + noise
                            clipped = min(ratio(time, suffix_mass),
                                          max(ratio(upper, suffix_mass), shifted))
                            recovered = (suffix_mass * (1 / clipped - 1) - time) / a
                            error = abs(recovered - total_count)
                            hard_error = abs((recovered - old_count) / repeats - count)
                            assert error <= 25*eta*R <= 36*eta*R
                            assert hard_error <= 50*eta*n <= 72*eta*n < Q(n, 3)
                            worst_endpoint = max(worst_endpoint, float(error / (eta*R)))
                            worst_count = max(worst_count, float(hard_error / (eta*n)))
                            coordinates += 1
    return (f"{coordinates:,} inverse stress cases, largest normalized errors "
            f"{worst_endpoint:.3f} eta*R and {worst_count:.3f} eta*n")


def verify_arbitrary_outputs(rng):
    for _ in range(180):
        masses = attainable_masses([Q(1), Q(3), Q(4)], rng.randrange(7))
        D, D_hat = (Q(rng.randint(1, 24)) for _ in range(2))
        F, F_hat = (Q(rng.randint(-12, 12), 12) for _ in range(2))
        brute_force = max(
            abs(physical_response(D, F, s, g) - physical_response(D_hat, F_hat, s, g))
            for s, g in product(masses, (-1, 0, 1))
        )
        discrepancy = max(abs(ratio(D, s) - ratio(D_hat, s)) for s in masses)
        formula = max(abs((1 - ratio(D, s))*F - (1 - ratio(D_hat, s))*F_hat)
                      + abs(ratio(D, s) - ratio(D_hat, s)) for s in masses)
        current = abs(F - F_hat)
        assert max(current, discrepancy) <= formula == brute_force <= current + 2*discrepancy
    # A two-dimensional value attaining equality by aligning the vectors.
    A, coefficient = (3, 4), Q(-1, 2)
    value = tuple(-Q(x, 5) for x in A)
    assert sqrt(sum((x + coefficient*g)**2 for x, g in zip(A, value))) == 5.5
    return "180 exact arbitrary-output cases and a two-dimensional maximizing value"


def effective_epochs(m, time):
    completed = (time - 1) // m
    return completed.bit_length()


def verify_epoch_counts():
    for m, time in product(range(1, 12), range(1, 292)):
        actual = {(1 << (((t - 1) // m).bit_length() - 1)) for t in range(m + 1, time + 1)}
        assert len(actual) == effective_epochs(m, time)
    for L, H, n in product(range(1, 24), range(17), range(1, 7)):
        limit = min(L // 2, H)
        eligible = [R for R in (1, 2, 4, 8, 16) if 2*n <= R <= limit]
        assert len(eligible) == max(0, limit.bit_length() - (2*n - 1).bit_length())
    for J, m in ((64, 1), (2**28, 3), (2**320, 9)):
        confidence = -log(1 - 0.2)
        # log shifts avoid constructing an effective horizon of 2**J rounds.
        n = int((log(J, 2) - log(4*confidence, 2)) // m)
        excluded = (2*n - 1).bit_length()
        assert n >= 3*m and 2*excluded <= J
        assert Q(J - excluded, 2**(m*n)) > confidence
    return "3,201 processed-prefix scale counts, 2,346 eligible-epoch counts, 3 explicit choices"


def epoch_trial(rng, mode, eta, H, length):
    m, w, delta = 2, 3, 0.2
    cutoff = ceil(2 * H * w / eta) if H else 1
    effective = min(length, cutoff) if H else 0
    epochs = effective_epochs(m, effective) if effective else 0
    grid = 1
    while Q(1, grid) > eta / 6:
        grid *= 2
    assert eta / 12 < Q(1, grid) <= eta / 6
    K = ceil(4 * grid**2 * log(2*m*max(1, epochs) / delta))
    budget = 1 << (K - 1).bit_length()
    true = [0] * m
    saved = [0] * m if H else []
    samples = [0] * m if H else []
    baseline, raw = [0] * m, [0] * m
    visited = set()
    joint = True
    largest = sampled_slots = discarded_prefixes = 0
    crossed = False
    for t in range(1, length + 1):
        slot = (t - 1) % m
        completed = (t - 1) // m
        bit = (int(true[slot]*grid >= sum(saved)//m) if mode == "adaptive"
               else rng.randrange(2) if mode == "random" else 1)
        true[slot] += bit
        if H == 0 or t > cutoff:
            assert not saved and not samples
            discarded_prefixes += 1
            if H:
                suffix = Q(H*w)
                for count in true:
                    assert suffix <= t and gap(Q(t + (w - 1)*count), Q(t), suffix) <= eta
            continue
        if completed == 0:
            saved[slot] = bit * grid
            if t == m:
                baseline = true[:]
        else:
            R = 1 << (completed.bit_length() - 1)
            visited.add(R)
            div = max(1, R // budget)
            sampled_slots += div > 1
            cap = min(R, 2*R // div)
            draw = int(bit and (mode == "forced" or rng.randrange(div) == 0))
            raw[slot] += draw
            samples[slot] = min(cap, samples[slot] + draw)
            assert samples[slot] == min(raw[slot], cap) <= 4*K + 1
            largest = max(largest, samples[slot])
            crossed |= raw[slot] > cap
            joint &= abs(div*raw[slot] - (true[slot] - baseline[slot])) * grid <= R
            if t == 2*m*R:
                saved = [min(grid, (R*a + grid*div*y + R) // (2*R))
                         for a, y in zip(saved, samples)]
                if joint:
                    assert all(abs(2*R*a - grid*n) <= 4*R for a, n in zip(saved, true))
                baseline, raw, samples = true[:], [0]*m, [0]*m
                estimates = [2*R*a for a in saved]
            else:
                estimates = [R*a + grid*div*y for a, y in zip(saved, samples)]
            if joint:
                for estimate, count in zip(estimates, true):
                    estimate = min(grid*((t + m - 1)//m), estimate)
                    D = t + (w - 1)*count
                    difference = abs((w - 1)*(estimate - count*grid))
                    assert 2*difference <= eta * D * grid
        if t == cutoff:
            suffix = Q(H*w)
            assert suffix <= t
            assert all(gap(Q(t + (w - 1)*n), Q(t), suffix) <= eta for n in true)
            saved.clear()
            samples.clear()
    assert len(visited) == epochs
    assert discarded_prefixes == length - effective
    if mode == "forced":
        assert crossed and not joint and sampled_slots > 0
    else:
        assert joint and not crossed
    return (f"{mode}, H={H}, eta={eta}: {len(visited)} epochs, {sampled_slots:,} "
            f"slots at p<1, max field {largest:,}, {discarded_prefixes:,} public-only prefixes")


def verify_terminal_separation():
    m, w, H = 2, 3, 1
    eta = Q(1, 256)
    for count_scale in (1, 9, 128):
        t = m * count_scale
        s = Q(w * count_scale)
        diameter = gap(Q(t), Q(2*t), s)
        assert diameter >= Q(1, 6) > 2*eta
    t = ceil(2*H*w / eta)
    assert gap(Q(t), Q(2*t), Q(H*w)) <= eta
    assert gap(Q(m), Q(2*m), Q(H*w)) > 2*eta
    # Below the exact short-horizon radius, the terminal pair has disjoint balls.
    for t in (24, 48, 96):
        s = Q(H*w)
        midpoint = (ratio(t, s) + ratio(2*t, s)) / 2
        center = s * (1/midpoint - 1)
        assert gap(t, center, s) == gap(2*t, center, s) == gap(t, 2*t, s)/2
    K = 37
    for L in (1, K-1, K, K+1, 2*K-1, 2*K, 8*K+9):
        divisor = 1 if L <= K else 1 << ((L // K).bit_length() - 1)
        expected_samples = Q(L, divisor)
        cap = min(L, ceil(2*expected_samples))
        assert cap <= 4*K
        if L > K:
            assert K <= expected_samples < 2*K
    return ("full-scale packing, late zero-bit terminal decoding, early separation, "
            "7 terminal sampling boundaries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=3109)
    args = parser.parse_args()
    rng = Random(args.seed)
    print(f"Pass 3 verification, seed {args.seed}")
    for report in verify_branching_programs():
        print(report)
    print(verify_conditional_failures())
    print(verify_embedding(rng))
    print(verify_arbitrary_outputs(rng))
    print(verify_epoch_counts())
    for case in (
        ("random", Q(1), 9000, 54_071),
        ("adaptive", Q(1), 9000, 54_071),
        ("forced", Q(1), 9000, 54_071),
        ("random", Q(1, 256), 1, 1_549),
        ("random", Q(7, 10), 1, 13),
        ("random", Q(1, 256), 1, 1),
        ("random", Q(1, 128), 0, 27),
    ):
        print(epoch_trial(rng, *case))
    print(verify_terminal_separation())


if __name__ == "__main__":
    main()
