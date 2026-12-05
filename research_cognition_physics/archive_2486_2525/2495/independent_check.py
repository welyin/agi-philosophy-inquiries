"""Finite-baseline Newtonian gradiometers on the same two-receipt counterrotor."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


def masses(load, bits, h=0.5, radius=1.0, alpha=0.25):
    for side in (-1, 1):
        for dock in range(4):
            angle = math.pi * (dock + side * sum(bits)) / 2
            yield (1 + alpha * load * (-1) ** dock,
                   (radius * math.cos(angle), radius * math.sin(angle), side * h))


def acceleration(sources, point):
    result = [0.0, 0.0, 0.0]
    for mass, position in sources:
        separation = [p - x for p, x in zip(position, point)]
        distance = math.sqrt(sum(v * v for v in separation))
        for i, v in enumerate(separation):
            result[i] += mass * v / distance**3
    return result


def gradiometer(load, bits, z, b):
    sources = list(masses(load, bits))
    gx, gy = [
        (acceleration(sources, p)[axis] - acceleration(sources, m)[axis]) / (2 * b)
        for axis, p, m in ((0, (b, 0, z), (-b, 0, z)),
                           (1, (0, b, z), (0, -b, z)))
    ]
    return gx - gy


def central_limit(z):
    return 3.0 * sum((1 + (z - height) ** 2) ** -2.5 for height in (-0.5, 0.5))


def assert_close(x, y, tol=3e-12):
    assert math.isclose(x, y, rel_tol=tol, abs_tol=tol), (x, y)


def audit():
    bits_list = list(itertools.product((0, 1), repeat=2))
    distances = (3.0, 4.5)
    locations = (0.0, sum(distances))
    b = 0.1
    gains = (0.83, 1.27)
    amplitudes = (1.11, 0.91)
    kernels = [gradiometer(1, (0, 0), d, b) for d in distances]
    point_kernels = [central_limit(d) for d in distances]
    for d, kernel in zip(distances, kernels):
        for s, bits in itertools.product((-1, 0, 1), bits_list):
            assert_close(gradiometer(s, bits, d, b), s * (-1)**sum(bits) * kernel)
            assert_close(gradiometer(s, bits, -d, b), s * (-1)**sum(bits) * kernel)
            ports = list(masses(s, bits))
            assert_close(sum(m for m, _ in ports), 8)
            for i in range(3):
                assert_close(sum(m * xyz[i] for m, xyz in ports), 0)
            assert_close(sum(m * (xyz[0]**2 + xyz[1]**2) for m, xyz in ports), 8)
        assert_close(gradiometer(1, (0, 0), d, 1e-5), central_limit(d), 1e-10)

    outputs = []
    for i, station in enumerate(distances):
        row = []
        for j, source_center in enumerate(locations):
            contrast = 0.0
            for load, bits in itertools.product((-1, 1), bits_list):
                parity = (-1) ** sum(bits)
                signal = gains[i] * amplitudes[j] * gradiometer(
                    load, bits, station - source_center, b)
                nuisance = (0.21 + 0.37 * load * (i + 1) - 0.14 * bits[0] * (j + 1)
                            + 0.54 * bits[1] - 0.13 * bits[0] * bits[1])
                contrast += load * parity * (signal + nuisance) / 8
            assert_close(contrast, gains[i] * amplitudes[j] * kernels[(i + j) % 2])
            row.append(contrast)
        outputs.append(row)

    def cross(table):
        return math.sqrt(table[0][0] * table[1][1] / (table[0][1] * table[1][0]))

    r = cross(outputs)
    assert_close(r, kernels[0] / kernels[1])
    approximation = (distances[1] / distances[0])**5
    threshold = abs(r - approximation) / (r + approximation)
    sr, sa = math.sqrt(r), math.sqrt(approximation)
    nonoverlap = abs(sr - sa) / (sr + sa)
    e = 0.002
    for sign in (-1, 1):
        extremal = [[outputs[i][j] * (1 + e * sign * (-1)**(i + j))
                     for j in range(2)] for i in range(2)]
        assert_close(cross(extremal) / r, (1 + sign * e) / (1 - sign * e))
    # Same on all stations even at finite b: charges proportional to each
    # deposited source mass, probes with one fixed charge/mass ratio.
    electrostatic_fraction = 0.40
    biased = [[v * (1 + electrostatic_fraction) for v in row] for row in outputs]
    assert_close(cross(biased), r)
    return {
        "model_units": "a=G=mu=1; alpha=1/4, h=1/2; full span 2b=0.2",
        "distances": distances, "point_tidal_kernels": point_kernels,
        "finite_probes_signed_kernels": kernels, "pure_geometric_cross": r,
        "analytic_zero_baseline_ratio": point_kernels[0] / point_kernels[1],
        "d_to_minus_five_ratio": approximation,
        "one_fixed_observation_max_relative_cell_error_to_reject_power_law": threshold,
        "two_error_intervals_disjoint_if_relative_cell_error_below": nonoverlap,
        "source_gains": amplitudes, "probe_gains": gains,
        "balanced_mixed_contrasts": outputs,
        "bound_if_each_cell_is_0.002_relative": [r*(1-e)/(1+e), r*(1+e)/(1-e)],
        "electrostatic_fraction_of_gravity_example": electrostatic_fraction,
        "cross_ratio_with_electrostatic_term": cross(biased),
    }


def round_tree(value):
    if isinstance(value, dict):
        return {k: round_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [round_tree(v) for v in value]
    return round(value, 12) if isinstance(value, float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = Path(__file__).with_name("independent_results.json")
    data = json.dumps(round_tree(audit()), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.check:
        if out.read_text(encoding="utf-8") != data:
            raise SystemExit("2495 independent result mismatch")
    else:
        with out.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(data)
    print("2495 independent", hashlib.sha256(data.encode("utf-8")).hexdigest()[:12])
