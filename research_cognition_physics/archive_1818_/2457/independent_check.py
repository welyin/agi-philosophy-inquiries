"""Schwarzschild test-ray echo times in units G=c=M=1 at static r=20."""

import argparse
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np


R = 20.0
LAPSE = math.sqrt(1.0 - 2.0 / R)


@lru_cache(maxsize=None)
def quadrature(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return (1 + nodes) / 2, weights / 2


def path(periapsis, order):
    """Integrate both legs in v=sqrt(1-r_min/r); no turning-point pole."""
    q = periapsis
    assert 3.0 < q < R
    unit_nodes, weights = quadrature(order)
    end = math.sqrt(1.0 - q / R)
    v = end * unit_nodes
    square = v * v
    r = q / (1.0 - square)
    impact = q / math.sqrt(1.0 - 2.0 / q)
    radical = (2.0 * (q - 3.0) + (6.0 - q) * square - 2.0 * square**2) / q
    angular_weights = (4.0 * end) * weights / np.sqrt(radical)
    angle = angular_weights.sum()
    proper_time = LAPSE * np.dot(angular_weights, r**2 / (impact * (1.0 - 2.0 / r)))
    return float(angle), float(proper_time), impact


def self_return(windings, order):
    target = math.tau * windings
    lo, hi = 3.0, R
    for _ in range(60):
        mid = (lo + hi) / 2
        if path(mid, order)[0] > target:
            lo = mid
        else:
            hi = mid
    q = (lo + hi) / 2
    angle, elapsed, impact = path(q, order)
    assert abs(angle - target) < 1e-9
    launch = math.degrees(math.asin(impact * LAPSE / R))
    return np.array([q, impact, elapsed, launch])


def rounded(value):
    return round(float(value), 8)


def run():
    roots = [self_return(n, 128) for n in (1, 2, 3)]
    for n, row in enumerate(roots, 1):
        assert np.max(abs(row - self_return(n, 192))) < 2e-8
    measurements = []
    for n, (q, b, elapsed, launch) in enumerate(roots, 1):
        measurements.append(dict(turns=n, periapsis=rounded(q), impact=rounded(b),
                                 proper_time=rounded(elapsed), local_launch_degrees=rounded(launch)))

    spacing = []
    for first, second in zip(roots, roots[1:]):
        difference = second[2] - first[2]
        low = math.tau * LAPSE * second[1]
        high = math.tau * LAPSE * first[1]
        assert low < difference < high
        spacing.append(dict(time=rounded(difference), lower=rounded(low), upper=rounded(high)))

    # Inspect independently d tau / d Phi = lapse(R) b at an off-grid launch.
    q, step = 3.45, 2e-5
    plus, minus = path(q + step, 128), path(q - step, 128)
    slope = (plus[1] - minus[1]) / (plus[0] - minus[0])
    expected = LAPSE * path(q, 128)[2]
    assert abs(slope - expected) < 2e-8
    # A predeclared 100 M proper clock window catches only first two returns.
    cut = 100.0
    assert roots[1][2] < cut < roots[2][2]
    assert roots[0][1] > roots[1][1] > roots[2][1] > math.sqrt(27)
    mean_in_by_port = [0.5, 0.5, 0.0, 0.0]
    mean_monitored = sum(mean_in_by_port) / 4.0
    late_fraction_budget = 0.01
    return dict(units="M for length, GM/c^3 for time; M=G=c=1",
                receiver_radius=R, impact_critical=rounded(math.sqrt(27.0)),
                self_returns=measurements, successive_clock_spacing=spacing,
                asymptotic_spacing=rounded(math.tau * LAPSE * math.sqrt(27.0)),
                clock_cut=cut, returns_before_clock_cut=[1, 2],
                off_grid_derivative=rounded(slope), expected_derivative=rounded(expected),
                thermal_example=dict(mean_monitored_count=mean_monitored,
                                     max_expected_late_fraction=late_fraction_budget,
                                     all_startup_misclassification_bound=mean_monitored * late_fraction_budget),
                round2457_unequal_temperatures=dict(mean_monitored_count=(0.5 + 0.25) / 4,
                    all_startup_bound_including_rejected_launches=late_fraction_budget * (0.5 + 0.25) / 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    path_out = Path(__file__).with_name("independent_results.json")
    data = (json.dumps(result, indent=2) + "\n").encode("utf-8")
    if args.check:
        assert result == json.loads(path_out.read_text(encoding="utf-8"))
    else:
        path_out.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
