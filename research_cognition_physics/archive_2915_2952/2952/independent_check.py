"""Independent density matrices, material cell geometry, and finite count bounds."""
import argparse
import importlib.util
import itertools
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent


def entropy(rho):
    eig = np.linalg.eigvalsh(rho)
    return float(-sum(x * math.log(x) for x in eig if x > 0))


def binary(p):
    return -p * math.log(p) - (1 - p) * math.log1p(-p)


def material(s, dimensions):
    # Three labeled vectors join integer sites of the original cubic material.
    edges = np.array([[dimensions[0], dimensions[0], 0], [-dimensions[1], dimensions[1], 0],
                      [0, 0, dimensions[2]]], dtype=float)
    f = np.array([[math.cosh(s), math.sinh(s), 0], [math.sinh(s), math.cosh(s), 0], [0, 0, 1.]])
    edge = edges @ f.T
    area = 2 * sum(np.linalg.norm(np.cross(u, v)) for u, v in itertools.combinations(edge, 2))
    volume = abs(np.linalg.det(edge))
    native = np.linalg.norm(f, axis=0)
    faces = (f.T @ f) / np.outer(native, native)
    angular = np.sum(np.triu(faces, 1) ** 2)
    length_diag = np.linalg.norm(f @ (np.array([1, 1, 0]) / math.sqrt(2)))
    return area, volume, native, angular, length_diag


def donor(beta, jac, radius):
    H = np.array([[0., -jac], [-jac, 0.]])
    energies, states = np.linalg.eigh(H)
    raw = np.exp(-beta * energies)
    probs = raw / sum(raw)
    rho = (states * probs) @ states.T
    # Physical occupation factors |left,right> in {|00>,|01>,|10>,|11>}.
    both = np.zeros((4, 4))
    both[1:3, 1:3] = rho
    left = np.trace(both.reshape((2, 2, 2, 2)), axis1=1, axis2=3)
    p = float(probs[0])
    S = entropy(both)
    assert np.allclose(left, np.eye(2) / 2)
    assert abs(S - binary(p)) < 3e-15
    assert abs(p - (1 / (1 + math.exp(-2 * beta * jac)))) < 2e-15
    lo, hi = p - radius, p + radius
    assert 0.5 < lo < hi < 1
    return {"ground_parity_probability": p, "both_ends_entropy": S, "one_end_entropy": entropy(left),
            "statistical_and_systematic_entropy_box": [binary(hi), binary(lo)],
            "energy": float(probs @ energies), "free_energy": -math.log(sum(raw)) / beta,
            "crossed_cut_mutual_information": 2 * entropy(left) - S}


def calculate():
    cfg = json.loads((BASE / "inputs.json").read_bytes())
    prev = json.loads((BASE / cfg["base_material"]).read_bytes())
    trial = cfg["trials_per_probe_setting"]
    # Multiset for the probability of the energy-ground outcome.
    eps = math.sqrt(math.log(2 * cfg["number_of_settings"] / cfg["joint_failure"]) / (2 * trial))
    radius = eps + cfg["total_systematic_probability_error"]
    lo, hi = [material(s, cfg["dimensions_in_cell_units"]) for s in [-cfg["s"], cfg["s"]]]
    assert np.allclose(lo[2], hi[2]) and abs(hi[3] - lo[3]) < 1e-14
    delta_area = hi[0] - lo[0]
    delta_area_width = 2 * cfg["max_area_error_each_a2"]
    assert 0 < delta_area_width < delta_area
    ref_lower = prev["single_bond_half_gap_at_l_over_a_1p1"]
    ref_upper = prev["single_bond_half_gap_at_l_over_a_0p9"]
    j0 = math.sqrt(ref_lower * ref_upper)
    kappa = math.log(ref_upper / ref_lower) / 0.2
    J = [j0 * math.exp(-kappa * (r[4] - 1)) for r in (lo, hi)]
    # Independently compare all physical open momenta and every closed
    # entry without allocating a square (125007)^2 matrix.
    spec = importlib.util.spec_from_file_location("registered_hard_block", BASE / cfg["molecular_block"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = json.loads((BASE / cfg["calibrated_light_and_recoil"]).read_bytes())
    _, h, _, _ = module.build(2, "hard", source)
    close = h[1:, 1:] - h[0, 0] * np.eye(len(h) - 1)
    p = 2 * math.pi * np.arange(50) / 50
    k = 3 * math.pi / 5
    factors = [(np.cos(p) + np.cos(k - p))[:, None, None],
               2 * np.cos(p)[None, :, None], 2 * np.cos(p)[None, None, :]]
    bands = [-2 * sum(c * j0 * np.exp(-kappa * (length - 1))
                      for c, length in zip(factors, endpoint[2])) for endpoint in (lo, hi)]
    assert bands[0].size == 125000
    diff_open = float(np.max(abs(bands[0] - bands[1])))
    diff_close = max(float(np.max(abs((close + np.eye(len(close))*coeff*lo[3])
                                  - (close + np.eye(len(close))*coeff*hi[3]))))
                     for coeff in (0, cfg["corner_alternative"]))
    assert diff_open < 1e-13 and diff_close < 1e-13
    result = {"material_areas": [lo[0], hi[0]], "material_volumes": [lo[1], hi[1]],
              "full_pair_block": {"open_count": bands[0].size, "internal_count": len(close),
                                  "max_open_entry_error": diff_open, "max_closed_entry_error": diff_close},
              "delta_area": delta_area, "native_lengths_at_either_sign": list(hi[2]),
              "angular_even": hi[3], "probe_hops_minus_plus": J,
              "statistical_probability_halfwidth": eps, "combined_probability_radius": radius}
    slope_boxes = []
    robust_boxes = []
    for beta in cfg["beta"]:
        cold, hot = [donor(beta, jac, radius) for jac in J]
        ds = hot["both_ends_entropy"] - cold["both_ends_entropy"]
        dh = [hot["statistical_and_systematic_entropy_box"][0] - cold["statistical_and_systematic_entropy_box"][1],
              hot["statistical_and_systematic_entropy_box"][1] - cold["statistical_and_systematic_entropy_box"][0]]
        slopebox = [dh[0] / (delta_area + delta_area_width), dh[1] / (delta_area - delta_area_width)]
        dw = hot["free_energy"] - cold["free_energy"]
        du = hot["energy"] - cold["energy"]
        assert abs(du - dw - ds / beta) < 1e-14
        # Possible budget allocation, independent of the target. Includes no
        # automatic authorization of an energy-basis receiver or calibration.
        instrument = (max(J) * 0.01 / 2 + (beta + 0.01) * prev["single_bond_error_including_measured_length"] / 2
                      + 0.0003 + 0.0001 + 0.5 * 0.01 * prev["single_bond_error_including_measured_length"])
        assert instrument < cfg["total_systematic_probability_error"]
        result[str(beta)] = {"endpoint_minus": cold, "endpoint_plus": hot, "entropy_change": ds,
                             "slope": ds / delta_area, "slope_box": slopebox, "minimum_reversible_work": dw,
                             "isothermal_heat_into_probe": ds / beta, "mean_energy_change": du,
                             "example_shared_p_calibration_budget": instrument}
        slope_boxes.append(slopebox)
        # On the same simultaneous coverage event, the center can move
        # by one radius before a reported interval adds its own radius.
        # Apply the same doubling to the measured area endpoints.
        worst_minus, worst_plus = [donor(beta, jac, 2 * radius) for jac in J]
        worst_lo = worst_plus["statistical_and_systematic_entropy_box"][0] - worst_minus["statistical_and_systematic_entropy_box"][1]
        worst_hi = worst_plus["statistical_and_systematic_entropy_box"][1] - worst_minus["statistical_and_systematic_entropy_box"][0]
        robust = [worst_lo/(delta_area+2*delta_area_width), worst_hi/(delta_area-2*delta_area_width)]
        result[str(beta)]["outer_slope_box_over_all_covered_measured_centers"] = robust
        robust_boxes.append(robust)
    result["gap_of_slope_boxes"] = slope_boxes[1][0] - slope_boxes[0][1]
    result["jointly_covered_centers_minimum_separation"] = robust_boxes[1][0] - robust_boxes[0][1]
    assert result["jointly_covered_centers_minimum_separation"] > 0
    assert result["gap_of_slope_boxes"] > 0
    return result


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            compare(x, y)
    else:
        assert math.isclose(a, b, abs_tol=2e-12, rel_tol=2e-11), (a, b)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    args = p.parse_args()
    ans = calculate()
    path = BASE / "independent_results.json"
    if args.write:
        path.write_text(json.dumps(ans, indent=2) + "\n", encoding="utf-8")
    else:
        compare(ans, json.loads(path.read_bytes()))
        print("2952 independent full-bond/one-site, area and joint finite-count slope checks passed")

