"""Exact output-kernel certificates and diameter obstruction on finite panels."""
import argparse
import hashlib
import itertools
import json
from fractions import Fraction as F
from pathlib import Path


def independent_pair(p, q):
    return [(1-p)*(1-q), (1-p)*q, p*(1-q), p*q]


def law(p, q, c01, c10):
    mixed_rows = [[c, F(1, 2)-c, F(1, 2)-c, c] for c in (c01, c10)]
    rows = [[1, 0, 0, 0], *mixed_rows, [0, 0, 0, 1]]
    weights = independent_pair(p, q)
    return [sum(w*row[k] for w, row in zip(weights, rows)) for k in range(4)]


def tv(a, b):
    return sum(abs(x-y) for x, y in zip(a, b)) / 2


def sample_twice_on_request(p, q):
    # Two selector coins are independent. Under selectors 00 or 11, call
    # the same source twice with fresh resources; never reuse a single draw.
    joint = [F(0)] * 4
    for choice_a, choice_b in itertools.product([p, q], repeat=2):
        for k, mass in enumerate(independent_pair(choice_a, choice_b)):
            joint[k] += mass / 4
    return joint


def finite_kernel_certificate():
    grid = [F(j, 20) for j in range(21)]
    worst = F(0)
    worst_at = []
    for p, q in itertools.product(grid, repeat=2):
        row = law(p, q, F(1, 6), F(1, 6))
        mean = (p+q)/2
        assert sum(row) == 1
        assert row[1]+row[3] == row[2]+row[3] == mean
        target = independent_pair(mean, mean)
        assert sample_twice_on_request(p, q) == target
        assert tv(law(p, q, F(0), F(0)), target) == (p-q)**2 / 2
        gap = tv(row, target)
        if gap > worst:
            worst, worst_at = gap, [(p, q)]
        elif gap == worst:
            worst_at.append((p, q))
    assert worst == F(1, 6)
    # No symmetry assumed: scan two independent kernel rows at three witnesses.
    lower_candidates = {}
    for i, j in itertools.product(range(25), repeat=2):
        a, b = F(i, 48), F(j, 48)
        choices = [(F(0), F(1)), (F(1), F(0)), (F(1, 2), F(1, 2))]
        errors = [tv(law(p, q, a, b), independent_pair((p+q)/2, (p+q)/2))
                  for p, q in choices]
        assert errors == [2*abs(a-F(1, 4)), 2*abs(b-F(1, 4)), (a+b)/2]
        lower_candidates[(a, b)] = max(errors)
    assert min(lower_candidates.values()) == F(1, 6)
    optimum = [ab for ab, e in lower_candidates.items() if e == F(1, 6)]
    assert optimum == [(F(1, 6), F(1, 6))]
    # At fixed q=0 any single-access circuit is affine in p. The 11 entry
    # of the desired two independent outputs instead has nonzero second difference.
    endpoint_curve = [independent_pair(p/2, p/2)[3] for p in (F(0), F(1, 2), F(1))]
    curvature = endpoint_curve[0] + endpoint_curve[2] - 2*endpoint_curve[1]
    assert curvature == F(1, 8)
    return {"tested_laws": len(grid)**2, "asymmetric_kernels": len(lower_candidates),
            "optimal_tv": str(worst),
            "witnesses": [[str(a), str(b)] for a, b in worst_at],
            "fresh_source_max_total_draws": 2, "single_access_second_difference": str(curvature)}


def interval_distortion():
    grid = [F(j, 6) for j in range(7)]
    eccentricity = [max(abs(p-q) for q in grid) for p in grid]
    assert eccentricity == [max(p, 1-p) for p in grid]
    # Check every bijection of these seven points sending center to the boundary.
    gaps = []
    for image in itertools.permutations(grid):
        if image[3] != 0:
            continue
        gaps.append(max(abs(abs(image[i]-image[j]) - abs(p-q))
                        for i, p in enumerate(grid) for j, q in enumerate(grid)))
    assert min(gaps) >= F(1, 2)
    # A convex, non-strict norm ball (triangle with a plateau in distances
    # to some extremals) still has nonconstant eccentricity in sup metric.
    triangle = [(F(i, 12), F(j, 12)) for i in range(13) for j in range(13-i)]
    def ecc(x):
        return max(max(abs(u-v) for u, v in zip(x, y)) for y in triangle)
    center_e = ecc((F(1, 3), F(1, 3)))
    assert center_e == F(2, 3) and ecc((F(0), F(0))) == F(1)
    return {"interval_bijections": len(gaps), "min_panel_distance_distortion": str(min(gaps)),
            "triangle_interior_eccentricity": str(center_e), "triangle_diameter": "1"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = {"round": 2691, "kernel": finite_kernel_certificate(), "geometry": interval_distortion()}
    path = Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("2691 independent PASS", hashlib.sha256(path.read_bytes()).hexdigest()[:12])


if __name__ == "__main__":
    main()
