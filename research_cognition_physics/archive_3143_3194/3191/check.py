"""Test positive local link weights against same-ensemble pion measurements."""
import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def pole(mass, momentum_squared):
    return mass**2 / (mass**2 + momentum_squared)


def direct_weight(form, mass, x):
    base = pole(mass, x)
    return (form - base) / (1 - base)


def check_chain_vertices():
    for a, b, g in [(1, 1, 0.7), (1.3, 0.4, 0.8), (0.8, 1.6, 1.2)]:
        u, v = g**2 * a, g**2 * (a + 2*b)
        weights = 1 / np.array([a, b, a])
        weights /= weights.sum()
        c = 0.5 * (1 - u / v)
        for x in (0, 0.3, 2):
            matrix = [[a+b+x/g**2, -b], [-b, a+b+x/g**2]]
            left, right = np.linalg.solve(matrix, [a, a])
            vertices = np.array([1+left, left+right, right+1]) / 2
            assert abs(float(weights @ vertices) - c - (1-c)*u/(x+u)) < 2e-15


def calculate(p):
    check_chain_vertices()
    x1, x2 = p["spacelike_a2Q2"]
    results = []
    for mq, rho, drho, f1, df1, f2, df2 in p["ensembles"]:
        c1, c2 = direct_weight(f1, rho, x1), direct_weight(f2, rho, x2)
        # Larger matrix element and smaller pole mass are most favorable to this class.
        f2_raised = (f2 + 2*df2) * (1 + p["sensitivity_relative_shift_on_F"])
        smallest_floor = pole(rho - 2*drho, x2)
        results.append({
            "am_quark": mq,
            "pole_floors_at_two_momenta": [round(pole(rho, x), 7) for x in (x1, x2)],
            "central_direct_weights": [round(c, 7) for c in (c1, c2)],
            "negative_weight_floor_at_x2": round(max(0, -c2), 7),
            "two_width_box_and_5pct_best_gap": round(smallest_floor - f2_raised, 7),
            "formal_signed_single_pole_prediction_at_x2_from_x1": round(c1 + (1-c1)*pole(rho, x2), 7),
        })
    m, r, dr = np.array(p["ensembles"]).T[:3]
    design = np.column_stack((np.ones_like(m), m))
    intercept, slope = np.linalg.lstsq(design / dr[:, None], r / dr, rcond=None)[0]
    log_poly = np.polynomial.Polynomial.fit(m, np.log(r), 3)
    for target in (0.39, 0.49):
        def continuation(h):
            product = np.prod(1 - h / m)
            return np.exp(log_poly(h) + (np.log(target) - log_poly(0)) * product)
        assert abs(continuation(0) - target) < 1e-12
        assert np.allclose([continuation(h) for h in m], r, atol=1e-13, rtol=0)
    return {"finite_volume_rows": results,
            "diagonal_linear_extrapolation_amrho_intercept_slope": [round(intercept, 8), round(slope, 8)],
            "smooth_positive_intercepts_reproducing_all_centers": [0.39, 0.49]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(json.loads((ROOT / "inputs.json").read_bytes()))
    if args.check:
        assert result == json.loads((ROOT / "results.json").read_bytes())
    else:
        print(json.dumps(result, indent=2))
