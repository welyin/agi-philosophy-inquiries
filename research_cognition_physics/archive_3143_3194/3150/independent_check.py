"""Reconstruct the winding-dependent collective revival, holonomies and ion check."""

import argparse
import json
import math
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np


def metric_form(x):
    x1, x2 = x
    return (18 * x1*x1 - 6*x1*x2 + 9*x2*x2) / 17


def residual_turns(m, w):
    # Remove the common m=0 phase at fixed w. tau=34L/(3v).
    m1, m2 = m
    b1, b2 = Fraction(w[1], 3), -Fraction(w[0], 3)
    at_m = metric_form((m1-b1, m2-b2))
    at_zero = metric_form((b1, b2))
    return (-Fraction(17, 3) * (at_m - at_zero)) % 1


def revival():
    comparisons = 0
    for w in product(range(-2, 3), repeat=2):
        for m in product(range(-4, 5), repeat=2):
            # 2 m^T K B w modulo 1, K=[[6,-1],[-1,3]].
            expected = Fraction(
                2*(m[0]*(6*w[1]+w[0]) + m[1]*(-w[1]-3*w[0])), 3
            ) % 1
            assert residual_turns(m, w) == expected
            comparisons += 1
    signed = {}
    for sign in (-1, 0, 1):
        turns = residual_turns((0, 1), (0, sign))
        theta = 2 * math.pi * float(turns)
        signed[str(sign)] = {
            "relative_turns_mod_one": str(turns),
            "logical_XY": [round(math.cos(theta), 9), round(math.sin(theta), 9)],
        }
    return {
        "tau_v_over_L": "34/3", "exact_pairs_cross_checked": comparisons,
        "second_winding": signed,
        "clock_error_1pct_winding_vs_zero_phase_bound_rad": round(4*math.pi/300, 9),
    }


def lattice_holonomy(length, temporal, spatial):
    b = np.array([[0, 1], [-1, 0]], dtype=float) / 3
    j = np.arange(length)
    spatial = np.asarray(spatial)
    temporal = np.asarray(temporal)
    # Add nonuniform and time-dependent oscillator excursions to the collective winding.
    def coordinates(t):
        phase = 2 * np.pi * j / length
        y = np.column_stack((np.cos(phase + 2*np.pi*t), 0.6*np.sin(2*phase - 2*np.pi*t)))
        return (2*np.pi*j[:, None]*spatial/length + 2*np.pi*t*temporal + y)

    def connection(x):
        s = np.roll(x, -1, axis=0) - x
        s[-1] += 2*np.pi*spatial
        return (s + np.roll(s, 1, axis=0)) @ b.T / (4*np.pi)

    path = [coordinates(t) for t in np.linspace(0, 1, 18)]
    line_integral = sum(float(np.sum(connection((x+y)/2)*(y-x))) for x, y in zip(path, path[1:]))
    expected = 2*np.pi*(temporal @ b @ spatial)
    assert abs(line_integral - expected) < 1e-11
    return round(line_integral / (2*np.pi), 9)


def ion_test():
    h, e = 6.62607015e-34, 1.602176634e-19
    area = 37e-12  # Noguchi et al., methods; perpendicular component only.
    period_gauss = h/e/area * 1e4
    return {
        "reported_loop_area_um2": 37,
        "predicted_perpendicular_field_period_gauss": round(period_gauss, 7),
        "reported_flux_period_in_h_over_e_abstract": [0.99, 0.07],
        "fit_coefficient_in_cos_2pi_xi_flux_figure3": [0.99, 0.07],
        "period_range_from_inverting_fit_coefficient": [round(1/1.06, 8), round(1/0.92, 8)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = {
        "round": 3150, "revival": revival(),
        "holonomies_in_turns_for_L_17_33_65": {
            "temporal_e1_spatial_e2": [lattice_holonomy(n, (1,0), (0,1)) for n in (17,33,65)],
            "temporal_e2_spatial_e1": [lattice_holonomy(n, (0,1), (1,0)) for n in (17,33,65)],
        },
        "three_ion_rotor_external_evidence": ion_test(),
    }
    output = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        if path.read_text(encoding="utf-8") != output:
            raise SystemExit("3150 independent result differs")
        print("3150 independent check passed")
    else:
        path.write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
