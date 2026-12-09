"""Predict the leading Ricci-flat optical split from finite spacelike current readings."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def constrain_slope(flat):
    u, v = flat["u_M2"]
    pu, pv = flat["reduced_screening_over_u_Mminus2"]
    eu, ev = flat["absolute_measurement_bound_Mminus2"]
    threshold = flat["minimum_pair_threshold_M2"]
    assert 0 < u < v and threshold > 0 and min(pu - eu, pv - ev) > 0
    first = [pu - eu, (1 + u / threshold) * (pu + eu)]
    second = [pv - ev, (1 + v / threshold) * (pv + ev)]
    intercept = (v * pu - u * pv) / (v - u)
    error = (v * eu + u * ev) / (v - u)
    tail = u * v / ((threshold + u) * (threshold + v))
    combined = [max(first[0], second[0], intercept - error),
                min(first[1], second[1], (intercept + error) / (1 - tail))]
    assert combined[0] <= combined[1]
    return first, combined, tail, error


def loop_reading(fixture, u):
    # Integrate the convergent Feynman-parameter log series using exact beta moments.
    # For each species the first omitted term bounds the integrated truncation error.
    n = fixture["terms"]
    total, error = 0.0, 0.0
    for m, charge in zip(fixture["masses_M"], fixture["charges_in_e"]):
        scale = 2 * fixture["alpha_unit"] * charge ** 2 / math.pi
        assert u / (4 * m ** 2) < 1
        for k in range(1, n + 2):
            beta = 1 / ((2 * k + 3) * math.comb(2 * k + 2, k + 1))
            term = scale * beta * (u / m ** 2) ** (k - 1) / (k * m ** 2)
            if k <= n:
                total += (1 if k % 2 else -1) * term
            else:
                error += term
    return total, error


def predict_phase(interval, setup, extra_c):
    w, opposite = setup["orthogonal_curvature_projections_M2"]
    assert math.isclose(w, -opposite) and w > 0
    scale = setup["omega_M"] * setup["path_length_per_M"] * w
    # delta_n/w = 8 c with lab normalization -U.ell=1 and action + c C F F.
    leading = [scale * (-slope / 3 + 8 * extra_c) for slope in reversed(interval)]
    combined_error = (scale * setup["conditional_combined_theory_and_background_error_in_delta_n_over_w_Mminus2"]
                      + setup["conditional_phase_readout_error_rad"])
    return {"leading_rad": leading,
            "conditional_readout_rad": [leading[0] - combined_error, leading[1] + combined_error]}


def evaluate(data):
    flat = data["flat_calibration"]
    first, both, tail, noise = constrain_slope(flat)
    setup = data["geometric_readout"]
    minimal = predict_phase(both, setup, 0.0)
    alternative = predict_phase(both, setup, setup["alternative_added_CFF_coefficient_Mminus2"])
    fixture = data["holdout_fixture"]
    # The population of species is not an argument of constrain_slope or predict_phase.
    generated = [loop_reading(fixture, u) for u in flat["u_M2"]]
    for (p, remainder), central, error in zip(generated, flat["reduced_screening_over_u_Mminus2"],
                                              flat["absolute_measurement_bound_Mminus2"]):
        assert abs(p - central) + remainder < error
    c = -sum(fixture["alpha_unit"] * q ** 2 / (360 * math.pi * m ** 2)
             for m, q in zip(fixture["masses_M"], fixture["charges_in_e"]))
    calculated_slope = -24 * c
    w1, w2 = setup["orthogonal_curvature_projections_M2"]
    delta_n = 4 * c * (w1 - w2)
    heldout_phase = setup["omega_M"] * setup["path_length_per_M"] * delta_n
    assert both[0] < calculated_slope < both[1]
    assert minimal["leading_rad"][0] < heldout_phase < minimal["leading_rad"][1]
    gap = alternative["conditional_readout_rad"][0] - minimal["conditional_readout_rad"][1]
    assert gap > 0
    return {
        "one_point_P0_interval": first,
        "two_point_P0_interval": both,
        "two_point_relative_spectral_remainder_bound": tail,
        "two_point_flat_measurement_error_bound": noise,
        "two_point_c_interval_Mminus2": [-both[1] / 24, -both[0] / 24],
        "lab_polarization_split_over_w_interval_Mminus2": [-both[1] / 3, -both[0] / 3],
        "minimal": minimal,
        "curvature_contact_alternative": alternative,
        "disjoint_phase_window_gap_rad": gap,
        "fixture": {"P_u": [p for p, _ in generated],
                    "log_series_tail_bounds": [err for _, err in generated],
                    "c_from_microscopic_couplings": c, "P0": calculated_slope,
                    "leading_delta_n": delta_n, "leading_phase_rad": heldout_phase},
    }


def same(left, right):
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same(v, right[k]) for k, v in left.items())
    if isinstance(left, list):
        return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--check", action="store_true")
    args = parser.parse_args()
    outputs = evaluate(json.loads((HERE / "inputs.json").read_bytes()))
    path = HERE / "results.json"
    if args.write:
        path.write_text(json.dumps(outputs, indent=2) + "\n", encoding="utf-8")
    else:
        assert same(outputs, json.loads(path.read_bytes()))
        print("2979: finite current-source bounds, curvature coefficient and differential phase verified")
