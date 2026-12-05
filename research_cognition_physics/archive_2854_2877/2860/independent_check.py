"""Enclose the cone-band coefficient and test positivity of a three-copy projector."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "2857" / "inputs.json"


def circle_trace(length, u):
    scale = (2 * math.pi / length) ** 2
    cutoff = math.ceil(math.sqrt(54 / (scale * u[0])))
    modes = scale * np.arange(1, cutoff + 1) ** 2
    values = 1 + 2 * np.sum(np.exp(-u[:, None] * modes), axis=1)
    first = cutoff + 1
    tail = 2 * math.exp(-u[0] * scale * first**2) / (
        -math.expm1(-u[0] * scale * (2 * first + 1))
    )
    return values, tail


def entropy_bracket(lengths, band):
    # Every e^(-lambda*u)/u is convex. Midpoints and trapezoids enclose the sum.
    a, b = band
    cells = 4096
    grid = np.linspace(a, b, 2 * cells + 1)
    h = (b - a) / cells
    x, tx = circle_trace(lengths[0], grid)
    y, ty = circle_trace(lengths[1], grid)
    weight = np.exp(-grid) / (12 * grid)
    integrand = weight * x * y
    tail = (b - a) * weight[0] * (tx * y[0] + ty * x[0] + tx * ty)
    lower = h * math.fsum(integrand[1::2])
    upper = h * (math.fsum(integrand[2:-1:2]) + (integrand[0] + integrand[-1]) / 2)
    pad = 1e-10 * max(1, upper)
    return [lower - pad, upper + tail + pad]


def witness(lengths, band, k):
    slo, shi = entropy_bracket(lengths, band)
    xlo, xhi = slo / (2 * k), shi / (2 * k)
    # Directly from the normalized k-sheet moments, using monotonicity in x=C/k.
    plo, phi = math.exp(-1.5 * xhi), math.exp(-1.5 * xlo)
    tlo, thi = math.exp(-8 * xhi / 3), math.exp(-8 * xlo / 3)
    gap_lo = (3 * plo - 1) / 2 - thi
    gap_hi = (3 * phi - 1) / 2 - tlo
    assert plo > .5 and gap_lo > 0
    lambda_bound = (1 + math.sqrt(2 * plo - 1)) / 2
    assert lambda_bound**3 > thi
    return {
        "lengths_in_inverse_mass": lengths,
        "u_interval": band,
        "k": k,
        "S_bracket": [slo, shi],
        "purity_bracket": [plo, phi],
        "third_moment_bracket": [tlo, thi],
        "third_moment_violation_bracket": [gap_lo, gap_hi],
        "antisymmetrizer_expectation_upper": -gap_lo / 3,
        "largest_eigenvalue_cube_violation_lower": lambda_bound**3 - thi,
    }


def calculate():
    parameters = json.loads(OLD.read_text(encoding="utf-8"))
    rows = []
    for shape, lengths in parameters["rectangles_in_inverse_higgs_mass"].items():
        windows = [(parameters["proper_time_band_in_inverse_mass_squared"], 16), ([1, 1.1], 1)]
        for band, k in windows:
            rows.append({"shape": shape, **witness(lengths, band, k)})
    return {"old_input": "../2857/inputs.json", "quadrature_cells": 4096, "tests": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    options = parser.parse_args()
    result = calculate()
    destination = HERE / "independent_results.json"
    if options.write:
        destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        expected = json.loads(destination.read_text(encoding="utf-8"))
        assert expected.keys() == result.keys() and len(expected["tests"]) == len(result["tests"])
        assert expected["old_input"] == result["old_input"]
        assert expected["quadrature_cells"] == result["quadrature_cells"]
        for old, new in zip(expected["tests"], result["tests"]):
            assert old.keys() == new.keys() and old["shape"] == new["shape"]
            for key in new.keys() - {"shape"}:
                np.testing.assert_allclose(new[key], old[key], rtol=1e-12, atol=1e-13)
    print("2860 independent cone coefficient and antisymmetrizer checks passed")
