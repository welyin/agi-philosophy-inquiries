"""Recover the contact-order coefficients by finite differences on selected physical blocks."""

from fractions import Fraction
from itertools import combinations


def verify_order():
    forward = []
    for m in range(4):
        addresses = range(m + 1)
        # Slot m contains the sole weak address. Use explicit subsets to count incidences.
        forward.append([sum(m in subset for subset in combinations(addresses, r + 1))
                        for r in range(4)])
    assert forward == [[1, 0, 0, 0], [1, 1, 0, 0], [1, 2, 1, 0], [1, 3, 3, 1]]
    for r in range(4):
        observations = [row[r] for row in forward]
        coefficients = []
        while observations:
            coefficients.append(observations[0])
            observations = [right - left for left, right in zip(observations, observations[1:])]
        assert coefficients == [int(j == r) for j in range(4)]
    sample = [Fraction(1, 3), Fraction(1, 6), Fraction(-5, 18), Fraction(0)]
    observed = [sum(a*b for a, b in zip(row, sample)) for row in forward]
    assert observed == [Fraction(1, 3), Fraction(1, 2), Fraction(7, 18), Fraction(0)]
    return {"forward_incidence_rows": forward, "higher_order_example_phases_in_pi": list(map(str, observed))}
