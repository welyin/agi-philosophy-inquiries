"""Current response and electromagnetic mass of a two-site chiral chain."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def integral(u, v, limit=None):
    if math.isclose(u, v, rel_tol=1e-13):
        return u if limit is None else u * limit / (u + limit)
    if limit is None:
        logarithm = math.log(v / u)
    else:
        logarithm = math.log1p(limit * (v - u) / (u * (v + limit)))
    return u * v * logarithm / (v - u)


def endpoint_transfer(u, v, x):
    # g = 1 is a change of normalization of the internal vector variables.
    a, b = u, (v - u) / 2
    matrix = np.array([[a + b + x, -b], [-b, a + b + x]])
    right_response = np.linalg.solve(matrix, np.array([a, 0.0]))[1]
    return right_response * (a + 2 * b) / b


def evaluate(p):
    u = (p["rho_MeV"] / 1000) ** 2
    factor = 1e6 * 3 / (4 * math.pi * p["inverse_alpha"])
    lattice = p["JLQCD"]
    cutoff = lattice["dimensionless_cut_squared"] * (p["hbarc_GeV_fm"] / lattice["spacing_fm"]) ** 2
    benchmarks = {}
    for tag, v in [("equal_links", 3 * u), ("two_resonances", p["axial_fit_GeV"] ** 2)]:
        for x in [0, 0.25, 0.8, cutoff, 14]:
            assert math.isclose(endpoint_transfer(u, v, x), u * v / ((x + u) * (x + v)), rel_tol=2e-14)
        half = math.sqrt(u * v)
        assert math.isclose(2 * integral(u, v, half), integral(u, v), rel_tol=2e-15)
        benchmarks[tag] = {
            "axial_mass_GeV": round(math.sqrt(v), 7),
            "half_weight_Q2_GeV2": round(half, 8),
            "finite_MeV2": round(factor * integral(u, v, cutoff), 6),
            "full_MeV2": round(factor * integral(u, v), 6),
        }
    low = lattice["chiral_low_MeV2"][0] / factor
    largest_u = low * cutoff / (cutoff - low)
    width = lattice["spacing_width_fm"]
    # Conservative parameter-box corner for the two-mode lower bound (quoted scales only).
    u_min = ((p["rho_MeV"] - sum(p["rho_errors_MeV"])) / 1000) ** 2
    xmin = lattice["dimensionless_cut_squared"] * (p["hbarc_GeV_fm"] / (lattice["spacing_fm"] + width)) ** 2
    shape = p["shape_check"]
    anchor = shape["Q2_anchor_GeV2"]
    loss = -math.log(shape["higher_mode_transfer_at_anchor"])
    extra_bounds = []
    for x in shape["probe_Q2_GeV2"]:
        ratio = x / anchor
        single = 1 / (1 + ratio * math.expm1(loss))
        limit = math.exp(-ratio * loss)
        low_r, high_r = sorted((limit, single))
        for count in (2, 3, 7, 200):
            extra = math.exp(-count * math.log1p(ratio * math.expm1(loss / count)))
            assert low_r - 2e-15 <= extra <= high_r + 2e-15
        extra_bounds.append([x, round(low_r, 9), round(high_r, 9)])
    return {"conditional_predictions": benchmarks, "lattice_cut_Q2_GeV2": round(cutoff, 8),
            "all_two_mode_finite_floor_MeV2": round(factor * integral(u, u, cutoff), 6),
            "finite_floor_input_box_corner_MeV2": round(factor * integral(u_min, u_min, xmin), 6),
            "largest_vector_mass_matching_low_central_GeV": round(math.sqrt(largest_u), 8),
            "extra_mode_response_bounds": extra_bounds}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = evaluate(json.loads((HERE / "inputs.json").read_bytes()))
    if args.check:
        assert result == json.loads((HERE / "results.json").read_bytes())
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
