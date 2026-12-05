"""Moment-preserving defocusing tails and an all-starts focused-beam bound."""

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path


def moments(weights, order):
    return [sum(weight * pos**j for pos, weight in weights.items())
            for j in range(order + 1)]


def fixed_moment_tail(order, remote):
    assert order >= 1 and remote > 2 * order
    base = {i: Fraction(1, order + 1) for i in range(order + 1)}
    points = [*base, remote]
    epsilon = Fraction(1, 4 * (order + 1))
    alt = {}
    for pos in points:
        denominator = math.prod(pos - other for other in points if other != pos)
        correction = epsilon * Fraction(remote, denominator)
        alt[pos] = base.get(pos, 0) + correction
    assert all(w > 0 for w in alt.values())
    assert moments(base, order) == moments(alt, order)
    return base, alt


def diverging_area(x):
    if not x:
        return 1.0
    root = math.sqrt(x)
    return (math.sinh(root) / root)**2


def mean_area(weights):
    return math.fsum(float(w) * diverging_area(x) for x, w in weights.items())


def exponential_tail(argument, order):
    term = argument**(order + 1) / math.factorial(order + 1)
    terms = [term]
    for j in range(order + 2, order + 80):
        term *= argument / j
        terms.append(term)
    return math.fsum(terms)


def run():
    for p in range(1, 11):
        fixed_moment_tail(p, 2 * p + 1)
    rows = []
    for remote in (16, 64, 256, 1024):
        base, alt = fixed_moment_tail(3, remote)
        rows.append(dict(remote=remote, remote_probability=str(alt[remote]),
                         alternative_mean_area=round(mean_area(alt), 8)))
    assert rows[-1]["alternative_mean_area"] > 1e13
    good_cut, bad_rate, p = 0.2, 0.03, 3
    remainder = exponential_tail(2 * good_cut, p)
    mixed_error = (1 - bad_rate) * remainder + bad_rate / 2
    # Positive-curvature point beam: a high curvature slice just upstream of
    # the end can have large integral budget while the screen remains nonfocal.
    # Add one registered risky focus in the bad stratum, with area in [0,1].
    good_x, bad_x = 0.15, 8.0
    def focused_area(x):
        s = math.sqrt(x)
        return (math.sin(s) / s)**2
    def focus_poly(x, order):
        return sum((-1)**j * 2**(2*j+1)*x**j / math.factorial(2*j+2)
                   for j in range(order + 1))
    assert 0 < math.sqrt(bad_x) < math.pi
    exact = (1 - bad_rate) * focused_area(good_x) + bad_rate * focused_area(bad_x)
    predicted = (1 - bad_rate) * focus_poly(good_x, p) + bad_rate / 2
    assert abs(exact - predicted) <= mixed_error
    return dict(
        order=3,
        fixed_moments=[str(x) for x in moments(base, 3)],
        reference_mean_area=round(mean_area(base), 8),
        defocusing_tails=rows,
        convergence_class=dict(point_source_dimension=2, good_budget=good_cut,
             bad_rate=bad_rate, good_order=p, conditional_remainder=round(remainder, 10),
             all_launch_error_bound=round(mixed_error, 10),
             positive_curvature_example=dict(good_x=good_x, bad_x=bad_x,
                  actual_mean=round(exact, 10), midpoint_prediction=round(predicted, 10),
                  actual_error=round(abs(exact - predicted), 10))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    path = Path(__file__).with_name("independent_results.json")
    encoded = (json.dumps(result, indent=2) + "\n").encode("utf-8")
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_bytes(encoded)
    print(hashlib.sha256(encoded).hexdigest()[:12])
