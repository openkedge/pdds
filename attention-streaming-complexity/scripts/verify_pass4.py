#!/usr/bin/env python3
"""Finite checks of the CAST Paper II full-ball and growing-dictionary results."""

import argparse
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from itertools import product
from math import ceil, cos, exp, expm1, log1p, log2, pi, sin, sqrt
from random import Random

from verify_pass3 import effective_epochs, verify_conditional_failures


def parameters(m, rho):
    w = exp(rho)
    floor = exp(-rho)
    b = exp(-rho * min(1, sqrt(2 / m)))
    A = min(w - 1, (rho * sqrt(m) + expm1(rho) - rho) / m)
    return w, floor, b, A


def dyadic_at_most(x):
    denominator = 1
    while 1 / denominator > x:
        denominator *= 2
    assert x / 2 < 1 / denominator <= x
    return 1 / denominator


def slot_limits(m, t):
    rounds, remaining = divmod(t, m)
    return [rounds + (i < remaining) for i in range(m)]


def masses(t, q, counts):
    histogram = (t - sum(counts), *counts)
    absolute = sum(n * w for n, w in zip(histogram, (1, *map(exp, q))))
    centered = t + sum(expm1(x) * n for x, n in zip(q, counts))
    return absolute, centered


def ball_queries(rng, m, rho):
    yield [0.0] * m
    yield [rho, *([0.0] * (m - 1))]
    yield [-rho, *([0.0] * (m - 1))]
    yield [-rho / sqrt(m)] * m
    for _ in range(12):
        vector = [rng.gauss(0, 1) for _ in range(m)]
        norm = sqrt(sum(x*x for x in vector))
        radius = rho * rng.choice((1.0, rng.random()))
        yield [radius * x / norm for x in vector]


def relaxed_gap(d, estimate):
    return 2 * abs(estimate - d) / (sqrt(d) + sqrt(estimate))**2


def physical_gap(d, estimate, mass):
    return 2 * mass * abs(estimate - d) / ((d + mass) * (estimate + mass))


def verify_ball(rng):
    cases = negative = 0
    worst_ratio = 0.0
    for m in (1, 2, 3, 8, 31, 128):
        for rho in (0.0, log1p(m), ceil(4*log1p(m))/4, log1p(m) + 0.25):
            w, basic_floor, b, A = parameters(m, rho)
            eta = 1 / 256
            beta = dyadic_at_most(min(0.25, eta * b / (6*A))) if A else 0.25
            basic_beta = dyadic_at_most(min(0.25, eta / (6*w*(w - 1)))) if w > 1 else 0.25
            assert b >= exp(-1.25*sqrt(2)) - 1e-14
            assert A <= 4.0
            for t in sorted({1, m, m + 1, 2*m - 1, 2*m, 4*m + 3, 71*m + 1}):
                limits = slot_limits(m, t)
                counts = [rng.randint(0, limit) for limit in limits]
                for q in ball_queries(rng, m, rho):
                    assert sum(x*x for x in q) <= rho*rho + 1e-11
                    negative += any(x < 0 for x in q)
                    d, centered = masses(t, q, counts)
                    assert abs(d - centered) <= 1e-12 * t
                    assert basic_floor*t - 1e-12*t <= d <= w*t + 1e-12*t
                    coeff = [expm1(x) for x in q]
                    assert sum(map(abs, coeff)) <= m*A + 1e-12
                    if t >= m:
                        assert d >= b*t - 1e-12*t
                    for grid, refined in ((basic_beta, False), (beta, True)):
                        # Coordinatewise signed worst-case error before clipping.
                        err = 3*grid*t/m if t > m else 0
                        estimate = [max(0, min(ceil(t/m), n + (err if a >= 0 else -err)))
                                    for n, a in zip(counts, coeff)]
                        raw = t + sum(a*n for a, n in zip(coeff, estimate))
                        decoded = max(basic_floor*t, raw)
                        assert decoded > 0 and abs(decoded - d) <= abs(raw - d) + 1e-12*t
                        bound = 3*grid*t*(A if refined else w - 1)
                        error = abs(decoded - d)
                        assert error <= bound + 1e-12*t
                        assert relaxed_gap(d, decoded) <= eta + 1e-12
                        worst_ratio = max(worst_ratio, error/d)
                        cases += 1

    # An admissible decoding program can receive estimates outside the success event.
    # This dyadic query lies in the ball and produces a raw mass below the floor.
    m, t, rho = 2, 3, log1p(2)
    q = (-0.75, -0.75)
    assert sum(x*x for x in q) <= rho*rho
    raw = t + 2 * sum(map(expm1, q))
    assert raw < t * exp(-rho)
    assert abs(max(t * exp(-rho), raw) - 1) < 1e-12

    # Optimize over a two-dimensional boundary by deterministic angular sampling.
    # The proof supplies the uniform bound, independent of this numerical search.
    boundary_cases = 0
    max_envelope_fraction = 0.0
    for rho in (0.125, log1p(2), 2.0, 4.0):
        _, _, _, A = parameters(2, rho)
        for sign in (-1, 1):
            best = 0.0
            for step in range(8192):
                angle = step * 2*pi / 8192
                coeff = abs(expm1(sign*rho*cos(angle))) + abs(expm1(rho*sin(angle)))
                best = max(best, coeff)
                boundary_cases += 1
            assert best <= 2*A + 1e-12
            max_envelope_fraction = max(max_envelope_fraction, best / (2*A))
    return (f"{cases:,} mass and error checks, {negative:,} signed query instances, "
            f"{boundary_cases:,} boundary evaluations, max relative mass error {worst_ratio:.8f}, "
            f"largest boundary/envelope ratio {max_envelope_fraction:.6f}")


def verify_ball_cutoff(rng):
    cases = transitions = 0
    for m, H, eta in product((1, 2, 7, 32), (1, 4, 23), (1/256, 7/16, 1.0)):
        rho = log1p(m)
        w, plain, b, _ = parameters(m, rho)
        cuts = ((ceil(2*H*w*w/eta), plain), (max(m, ceil(2*H*w/(eta*b))), b))
        for cutoff, floor in cuts:
            assert cutoff >= m
            for end in (1, m, cutoff - 1, cutoff, cutoff + 9*m):
                effective = min(end, cutoff)
                scheduled_last = (effective - 1) // m
                actual = sum(1 << j <= scheduled_last for j in range(scheduled_last.bit_length()))
                assert actual == effective_epochs(m, effective)
            for t in (cutoff, cutoff + 1, cutoff + 9*m):
                counts = [rng.randint(0, limit) for limit in slot_limits(m, t)]
                assert max(counts) <= ceil(t/m)
                for q in ball_queries(rng, m, rho):
                    d, _ = masses(t, q, counts)
                    public = t*floor
                    weights = (1, *map(exp, q))
                    maximum = H*max(weights)
                    attained = sum(rng.choice(weights) for _ in range(H))
                    assert 0 <= attained <= maximum + 1e-12
                    assert d + 1e-11*t >= t*floor
                    assert max(physical_gap(d, public, s) for s in (0, attained, maximum)) <= eta + 1e-12
                    assert 2*H*w/(floor*t) <= eta + 1e-12
                    cases += 1
            transitions += 1
    assert all(physical_gap(mass, 1, 0) == 0 for mass in (0.25, 1.0, 3.5))
    return f"{cases:,} public cutoff cases, {transitions} cutoff configurations, H=0 included"


def decimal_bound(k, j, delta):
    with localcontext() as ctx:
        ctx.prec = 210
        remain = Decimal(delta.denominator - delta.numerator) / Decimal(delta.denominator)
        probability = 1 - (remain.ln()/j).exp()
        threshold = -probability.ln()/Decimal(2).ln()/k
        return int(threshold.to_integral_value(rounding=ROUND_CEILING)) - 1


def success(width, n, j):
    return (1 - Fraction(1, 1 << (width*n)))**j


def verify_probability_rounding():
    grid = 0
    # The exhaustive route uses exact rational probabilities and enumerates n.
    for J, k, delta in product(range(2, 8), range(1, 5),
                               (Fraction(1, 1024), Fraction(1, 5), Fraction(49, 100))):
        candidates = []
        for j in range(1, J):
            bound = min(1 << (J-j-1), decimal_bound(k, j, delta))
            if bound >= 1:
                assert success(k, bound, j) < 1 - delta
            candidates.append(max(0, bound))
        literal = []
        for n in range(1, (1 << (J-2)) + 1):
            eligible = max(0, J - (2*n - 1).bit_length())
            if success(k, n, eligible) < 1 - delta:
                literal.append(n)
        assert max(candidates) == max(literal, default=0)
        grid += 1
    # Construct equality instances exactly to verify the strict inequality.
    ties = 0
    for k, n, j in product(range(1, 4), range(1, 7), range(1, 6)):
        delta = 1 - success(k, n, j)
        assert success(k, n, j) == 1 - delta
        assert success(k, n+1, j) > 1 - delta
        if n > 1:
            assert success(k, n-1, j) < 1 - delta
        ties += 1

    growth = 0
    for m, delta in product((1, 2, 7, 40), (2.0**-500, 0.2, 0.49)):
        X = 64*m*max(m, 20)
        J = 1 << X
        confidence = -log1p(-delta)
        n = int((X - log2(4*confidence)) // m)
        trimmed = X // (2*m)
        for hard_length in (n, trimmed):
            assert hard_length >= max(3*m, 20)
            excluded = (2*hard_length - 1).bit_length()
            assert excluded <= J//2
            assert log2(hard_length) >= 0.25*log2(X)
        assert Fraction(J - (2*n - 1).bit_length(), 1 << (m*n)) > confidence
        assert Fraction(J - (2*trimmed - 1).bit_length(), 1 << (m*trimmed)) > confidence
        growth += 1
    return f"{grid} exact eligibility inversions, {ties} strict ties, {growth} large-scale choices"


def verify_active_subsets(rng):
    recoveries = 0
    eta = Fraction(1, 256)
    for m, k in ((1, 1), (5, 1), (7, 2), (19, 4), (31, 7)):
        active = sorted(rng.sample(range(m), k))
        n = 3*k
        word = [{i for i in active if rng.randrange(2)} for _ in range(n)]
        counts = [sum(i in vector for vector in word) for i in range(m)]
        for R in (2*n, 2*n+1, 4*n-1):
            r = R // n
            block = [vector for vector in word for _ in range(r)] + [set()] * (R-r*n)
            assert len(block) == R
            assert [sum(i in vector for vector in block) for i in range(m)] == [
                r*count for count in counts
            ]
            time, suffix, upper = 2*m*R, (m+1)*R, 4*m*R
            for i in active:
                prior = rng.randrange(R+1)
                mass = time + m*(prior + r*counts[i])
                original = Fraction(suffix, mass + suffix)
                for noise in (-eta, eta):
                    observed = max(Fraction(suffix, upper+suffix),
                                   min(Fraction(suffix, time+suffix), original + noise))
                    total = (suffix*(1/observed-1)-time)/m
                    assert abs((total-prior)/r-counts[i]) <= 50*eta*n < Fraction(n, 3)
                    recoveries += 1
    return f"{recoveries} exact active-subset recoveries on the original slot schedule"


def verify_transition_kernels():
    probabilities = (1, 3, 2, 1, 3, 2, 1, 3, 2, 3, 1, 2, 1, 3)
    words = list(product((0, 1), repeat=3))
    frozen = [[0]*len(words) for _ in range(2)]
    # Enumerate maps jointly for all 12 transition tuples and 2 decoder tuples.
    for outcome in product((0, 1), repeat=len(probabilities)):
        numerator = 1
        for bit, p in zip(outcome, probabilities):
            numerator *= p if bit else 4 - p
        for initial in (0, 1):
            for index, word in enumerate(words):
                state = initial
                for layer, bit in enumerate(word):
                    state = outcome[4*layer + 2*state + bit]
                if outcome[12 + state]:
                    frozen[initial][index] += numerator
    for initial in (0, 1):
        for index, word in enumerate(words):
            law = (int(initial == 0), int(initial == 1))
            for layer, bit in enumerate(word):
                left, right = (probabilities[4*layer + 2*state + bit] for state in (0, 1))
                law = (law[0]*(4-left) + law[1]*(4-right), law[0]*left + law[1]*right)
            target = sum(x*y for x, y in zip(law, probabilities[12:]))
            assert Fraction(frozen[initial][index], 4**14) == Fraction(target, 4**4)
    return "16,384 frozen transition/decoder maps; 16 exact fixed-input output laws"


def verify_variable_values(rng):
    eta = Fraction(1, 256)
    checks = 0
    for length in (1, 2, 3, 7, 12, 16, 32, 125):
        for values in ([0]*length, [1]*length, [rng.randrange(2) for _ in range(length)]):
            c = 0
            for t, value in enumerate(values, 1):
                c += value
                for estimate in (c - eta*t, c + eta*t):
                    decoded = max(0, min(t, estimate)) / Fraction(t)
                    assert abs(decoded - Fraction(c, t)) <= eta
                    assert abs(t*decoded - c) <= eta*t
                    different_mass = 1 + t*t
                    assert different_mass*decoded / different_mass == decoded
                    checks += 1
    assert 1 > 2*eta  # Two normalized outputs at t=1 have disjoint error balls.
    return f"{checks:,} count/output checks at H=0, including disjoint first-prefix outputs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", default=4512, type=int)
    args = parser.parse_args()
    rng = Random(args.seed)
    print(f"Pass 4 verification, seed {args.seed}")
    print(verify_ball(rng))
    print(verify_ball_cutoff(rng))
    print(verify_probability_rounding())
    print(verify_active_subsets(rng))
    print(verify_transition_kernels())
    print(verify_conditional_failures())
    print(verify_variable_values(rng))


if __name__ == "__main__":
    main()
