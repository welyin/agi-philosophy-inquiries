"""Fold the primary LEP angular bins and predict disjoint signal regions."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def observed_window(rows, edges, angular_window):
    lo, hi = angular_window
    totals = {}
    for column, values in rows.items():
        totals[column] = sum(
            (right - left) * value
            for left, right, value in zip(edges, edges[1:], values)
            if lo < abs((left + right) / 2) < hi
        )
    return totals


def angular_integral(window, sign):
    lo, hi = window
    return 2 * ((hi - lo) + sign * (hi ** 3 - lo ** 3) / 3)


def test_one(rows, data):
    central = data["calibration_abs_cos"]
    edges = data["bin_edges"]
    train = observed_window(rows, edges, central)
    outputs = {"central": train}
    for name, window in data["holdout_abs_cos"].items():
        hold = observed_window(rows, edges, window)
        observed = hold["density"]
        ratios = [angular_integral(window, sign) / angular_integral(central, sign) for sign in (1, -1)]
        r_d, r_s = ratios
        zfit_ratio = hold["published_SM"] / train["published_SM"]
        result = {"held_out": hold, "dirac_transfer": r_d, "scalar_transfer": r_s,
                  "measured_ratio": observed / train["density"],
                  "published_SM_ratio": zfit_ratio, "SM_over_Dirac_Born_ratio": zfit_ratio / r_d,
                  "predicted_dirac_pb": r_d * train["density"], "predicted_scalar_pb": r_s * train["density"]}
        boxes = {}
        for k in data["box_multiples"]:
            lower = (observed - k * hold["total_errors"]) / (train["density"] + k * train["total_errors"])
            upper = (observed + k * hold["total_errors"]) / (train["density"] - k * train["total_errors"])
            assert 0 < lower < upper
            fractional_budget = data["illustrative_unmodelled_shape_transfer_fraction"]
            # The mixture fraction refers to the central calibration region.
            upper_fraction = (r_d - lower / (1 + fractional_budget)) / (r_d - r_s)
            boxes[str(k)] = {
                "allowed_ratio_if_all_bins_in_box": [lower, upper],
                "dirac_born_in_box": lower <= r_d <= upper,
                "scalar_born_in_box": lower <= r_s <= upper,
                "minimum_ratio_over_scalar_transfer": lower / r_s,
                "central_scalar_fraction_upper_with_extra_shape_budget": max(0, min(1, upper_fraction)),
            }
        result["boxes"] = boxes
        outputs[name] = result
    return outputs


def calculate(data):
    samples = {energy: test_one(rows, data) for energy, rows in data["data_by_GeV"].items()}
    for sample in samples.values():
        for name in ("shoulder", "outer"):
            assert sample[name]["boxes"]["1"]["dirac_born_in_box"]
            assert not sample[name]["boxes"]["3"]["scalar_born_in_box"]
    m, dm = data["Meyer_positive_muon_mass_over_electron"]
    physical_threshold = [(2 * (m + sign * dm)) ** 2 for sign in (-1, 1)]
    # Optical-theorem spectral densities rho(s) = alpha/(3pi) times shape.
    # z=velocity, ds/s^2=z dz/(2*m^2).
    # Dimensionless P0, units alpha/(6 pi m^2), integrate z times shape.
    slope_d = 1.5 / 3 - 0.5 / 5
    slope_s = 0.25 / 5
    assert math.isclose(slope_d / slope_s, 8)
    flat = json.loads((HERE / data["previous_flat_calibration"]).read_bytes())["flat_calibration"]
    u, v = flat["u_M2"]
    pu, pv = flat["reduced_screening_over_u_Mminus2"]
    eu, ev = flat["absolute_measurement_bound_Mminus2"]
    threshold = flat["minimum_pair_threshold_M2"]
    measured_ratios = [(pv - ev) / (pu + eu), (pv + ev) / (pu - eu)]
    scalar_mean_x = (1 / 5 - 1 / 7) / (1 / 5)
    dirac_mean_x = (1 - 4 / 5 + 1 / 7) / (1 - 1 / 5)
    def ratio_floor(mean_x):
        return 1 - (v - u) / (threshold / mean_x + v)
    scalar_floor, dirac_floor = ratio_floor(scalar_mean_x), ratio_floor(dirac_mean_x)
    assert dirac_floor < measured_ratios[0] < measured_ratios[1] < scalar_floor
    f_min = (scalar_floor - measured_ratios[1]) / (scalar_floor - dirac_floor)
    assert 0 < f_min < 1
    return {
        "LEP": samples,
        "muon_pair_energy_over_me": 2 * m,
        "quoted_mass_width_on_pair_energy_over_me": 2 * dm,
        "muon_pair_s_over_me2": 4 * m ** 2,
        "muon_pair_s_interval_from_one_quoted_mass_width": physical_threshold,
        "degenerate_equal_charge_complex_scalars_per_Dirac_same_flat_P0": slope_d / slope_s,
        "older_synthetic_spacelike_pair": {
            "ratio_interval": measured_ratios, "scalar_ratio_floor": scalar_floor,
            "dirac_ratio_floor": dirac_floor,
            "minimum_gap_between_scalar_and_measured_ratio": scalar_floor - measured_ratios[1],
            "minimum_dirac_share_of_Pu_if_only_dirac_and_complex_scalar": f_min,
        },
    }


def same(left, right):
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same(v, right[k]) for k, v in left.items())
    if isinstance(left, list):
        return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
    if isinstance(left, bool):
        return left is right
    return math.isclose(left, right, rel_tol=1e-11, abs_tol=1e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(json.loads((HERE / "inputs.json").read_bytes()))
    path = HERE / "results.json"
    if args.write:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        assert same(result, json.loads(path.read_bytes()))
        print("2981: both LEP angular holdouts, aperture transfer, spin ambiguity and tagged threshold checked")
