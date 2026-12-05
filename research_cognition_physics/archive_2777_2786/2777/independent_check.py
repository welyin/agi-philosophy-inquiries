"""Exact, independent audit of the finite stationary-echo inverse problem."""

import argparse
import json
from fractions import Fraction as Q
from itertools import product
from pathlib import Path


def squared_distance(first, second):
    return sum((Q(a) - Q(b)) ** 2 for a, b in zip(first, second, strict=True))


def solve_square(matrix, rhs):
    """Gauss-Jordan elimination over rational numbers; fail on singular inputs."""
    rows = [[Q(v) for v in row] + [Q(y)] for row, y in zip(matrix, rhs, strict=True)]
    for i in range(len(rows)):
        pivot = next((j for j in range(i, len(rows)) if rows[j][i]), None)
        if pivot is None:
            raise ValueError("singular anchor design")
        rows[i], rows[pivot] = rows[pivot], rows[i]
        divisor = rows[i][i]
        rows[i] = [v / divisor for v in rows[i]]
        for j, row in enumerate(rows):
            if j != i:
                factor = row[i]
                rows[j] = [a - factor * b for a, b in zip(row, rows[i], strict=True)]
    return [row[-1] for row in rows]


def lifted_fit(anchors, readings):
    origin = (0, 0, 0)
    matrix = [[1, *(-2 * a for a in anchor), -reading]
              for anchor, reading in zip(anchors, readings, strict=True)]
    return solve_square(matrix, [-squared_distance(a, origin) for a in anchors])


def run():
    origin = (0, 0, 0)
    anchors = [origin, (2, 0, 0), (0, 3, 0), (0, 0, 4), (2, 3, 8)]
    holdout = (3, -2, 1)
    location = (Q(1, 2), -1, Q(5, 2))
    speed_sq = Q(25, 4)
    readings = [squared_distance(a, location) / speed_sq for a in anchors]
    q, *position, fitted = lifted_fit(anchors, readings)
    assert tuple(position) == location and fitted == speed_sq
    assert q == squared_distance(origin, position)
    held_reading = squared_distance(holdout, location) / speed_sq
    assert squared_distance(holdout, position) == fitted * held_reading

    # Common shift in squared half-times preserves differences at all five sites.
    biased = [s + Q(1, 5) for s in readings]
    q_bias, *position_bias, speed_bias = lifted_fit(anchors, biased)
    residual = q_bias - squared_distance(origin, position_bias)
    assert position_bias == position and speed_bias == speed_sq and residual == Q(5, 4)

    # The five spanning anchors have an affine dependence unique up to scale.
    weights = (3, -1, -1, -2, 1)
    assert sum(weights) == 0
    assert all(sum(w * a[j] for a, w in zip(anchors, weights)) == 0 for j in range(3))
    numerator = sum(w * squared_distance(origin, a) for a, w in zip(anchors, weights))
    denominator = sum(w * s for s, w in zip(readings, weights))
    assert numerator == 32 and numerator / denominator == speed_sq
    error = Q(1, 100)
    budget = sum(abs(w) for w in weights) * error
    bound = budget / (abs(denominator) - budget)
    relative_errors = []
    for signs in product((-1, 1), repeat=5):
        perturbed = denominator + error * sum(w * sign for w, sign in zip(weights, signs))
        relative_errors.append(abs((numerator / perturbed) / speed_sq - 1))
    assert max(relative_errors) == bound

    sphere = [(3, 0, 0), (-3, 0, 0), (0, 3, 0), (0, -3, 0), (0, 0, 3), (0, 0, -3)]
    spherical_readings = [squared_distance(a, (1, 1, 1)) / speed_sq for a in sphere]
    inverted_readings = [squared_distance(a, (3, 3, 3)) / (3 * speed_sq) for a in sphere]
    assert spherical_readings == inverted_readings
    planar = [origin, (2, 0, 0), (0, 3, 0), (2, 3, 0), (1, 1, 0)]
    assert all(squared_distance(a, (2, 1, 3)) == squared_distance(a, (2, 1, -3))
               for a in planar)
    held_tamper = Q(2, 9)
    held_residual = fitted * (held_reading + held_tamper) - squared_distance(holdout, position)
    assert held_residual == fitted * held_tamper
    return {
        "round": 2777,
        "calculation": "exact rational lifted system",
        "position": [str(x) for x in position],
        "speed_squared": str(fitted),
        "squared_half_times": [str(s) for s in readings],
        "absolute_equation_error_after_common_squared_time_bias": str(residual),
        "holdout_squared_half_time": str(held_reading),
        "holdout_squared_length_error_after_falsification": str(held_residual),
        "squared_time_error_per_site": str(error),
        "largest_relative_speed_squared_error": str(max(relative_errors)),
        "coordinate_and_speed_alternatives_agree_at_all_six_cospherical_sites": True,
        "mirror_locations_agree_at_all_coplanar_sites": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="save the exact audit table")
    parser.add_argument("--check", action="store_true", help="compare to the saved table")
    args = parser.parse_args()
    result = run()
    path = Path(__file__).with_name("independent_results.json")
    if args.write:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.check and json.loads(path.read_text(encoding="utf-8")) != result:
        raise SystemExit("independent results differ")
    print(json.dumps(result, ensure_ascii=False, indent=2))
