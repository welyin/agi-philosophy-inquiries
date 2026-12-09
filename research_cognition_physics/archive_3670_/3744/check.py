"""Recover a same-device linear-to-nonlinear sideband holdout from Zenodo 7307901."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import zipfile


HERE = Path(__file__).resolve().parent
LABELS = ["alpha", "beta", "gamma"]


def read_data_archive(path, config):
    if hashlib.md5(path.read_bytes()).hexdigest() != config["zip_md5"]:
        raise ValueError("The archive differs from the authors' deposited version.")
    records = {}
    with zipfile.ZipFile(path) as archive:
        def timeseries(key):
            raw = archive.read("dataset/plot data/" + key)
            return [float(token) for token in raw.split()]

        prefixes = {
            "opt_detuned": "fig 2/c/opt_detuned",
            "opt_tuned": "fig 2/d/opt_tuned",
            "linear_blue": "fig 4/a/lin_blue",
            "second_detuned": "fig 5/a/nonlin_detuned_data",
            "second_tuned": "fig 5/b/nonlin_tuned_data",
            "area_detuned": "fig 5/d/nonlin_area_detuned_data",
            "area_tuned": "fig 5/d/nonlin_area_tuned_data"
        }
        for key, prefix in prefixes.items():
            records[key] = [timeseries(prefix + "_" + axis + ".txt") for axis in ["x", "y"]]
        for group in ["detuned", "tuned"]:
            values = []
            scan_extents = []
            for index in range(1, 16):
                name = f"dataset/raw data/fig 5/{group}/probe_tr{index}.csv"
                lines = archive.read(name).decode().splitlines()
                values.append(float(next(row.split("=")[1] for row in lines
                                         if row.startswith("# cavity_wavelength ="))))
                wavelengths = [float(row.split(",")[0]) for row in lines
                               if row.strip() and not row.startswith("#")]
                scan_extents.append([min(wavelengths), max(wavelengths)])
            records["probe_centers_nm_" + group] = values
            records["probe_scan_extents_nm_" + group] = scan_extents
    return records


def select_separated(x, y, separation, count):
    accepted = []
    for i in sorted(range(len(y)), key=y.__getitem__, reverse=True):
        if all(abs(x[i] - x[j]) >= separation for j in accepted):
            accepted.append(i)
        if len(accepted) == count:
            return sorted(x[j] for j in accepted)
    raise ValueError("Could not identify the requested number of separate resonances.")


def measure_sum_spectrum(record, named_sums, radius):
    x = [v / 1e6 for v in record[0]]
    y = record[1]
    by_name = {}
    for name, predicted in named_sums.items():
        competitors = [v for other, v in named_sums.items() if other != name]
        indices = [i for i in range(len(x)) if abs(x[i] - predicted) <= radius and
                   all(abs(x[i] - predicted) <= abs(x[i] - c) for c in competitors)]
        maximum = max(indices, key=y.__getitem__)
        edge = statistics.median([y[i] for i in indices[:3] + indices[-3:]])
        by_name[name] = {
            "predicted_MHz": predicted, "measured_peak_MHz": x[maximum],
            "residual_MHz": x[maximum] - predicted,
            "peak_minus_edge_median": y[maximum] - edge,
            "neighbour_distance_MHz": min(abs(c - predicted) for c in competitors),
            "possible_blend_within_window": min(abs(c - predicted) for c in competitors) < radius
        }
    return {
        "median_bin_width_MHz": statistics.median(b - a for a, b in zip(x, x[1:])),
        "unscreened_global_peak_MHz": x[max(range(len(y)), key=y.__getitem__)],
        "lines": by_name
    }


def calculate(data, cfg):
    c = cfg["c_m_per_s"]
    freq_o = {}
    for group, count in [("detuned", 1), ("tuned", 2)]:
        wavelengths, reflectance = data["opt_" + group]
        freq_o[group] = select_separated([c / x for x in wavelengths],
                                         [-r for r in reflectance], 3.0, count)
    split = freq_o["tuned"][1] - freq_o["tuned"][0]
    mechanical = select_separated([v / 1e6 for v in data["linear_blue"][0]],
                                  data["linear_blue"][1], cfg["mechanical_peak_separation_MHz"], 3)
    sums = {LABELS[i] + "+" + LABELS[j]: mechanical[i] + mechanical[j]
            for i, j in itertools.combinations_with_replacement(range(3), 2)}
    measured = {}
    areas = {}
    for group in ["detuned", "tuned"]:
        measured[group] = measure_sum_spectrum(data["second_" + group], sums,
                                               cfg["sum_peak_window_MHz"])
        x, y = data["area_" + group]
        peak = max(range(len(y)), key=y.__getitem__)
        areas[group] = {"n_sampled_detunings": len(x), "peak_relative_GHz": x[peak],
                        "peak_area": y[peak], "halfmax_relative_GHz": [
                            min(a for a, v in zip(x, y) if v >= y[peak] / 2),
                            max(a for a, v in zip(x, y) if v >= y[peak] / 2)]}
    beta, gamma = [v / 1000 for v in mechanical[1:]]
    first = cfg["optical_splitting_GHz"] / 2 + beta
    second = beta + gamma - cfg["optical_splitting_GHz"] / 2
    ko = cfg["FWHM_GHz"]["odd"] / 2
    ke = cfg["FWHM_GHz"]["even"] / 2

    def line_power(d):
        return 1 / (((d - first)**2 + ko**2) * ((d - second)**2 + ke**2))

    detunings = [min(first, second) + k / 100000 for k in
                 range(math.ceil(abs(first - second) * 100000) + 1)]
    two_pole = max(detunings, key=line_power)
    test_d = cfg["figure5_example_detunings_GHz"]
    freq_ranges = {}
    observed_ranges = {}
    outside = {}
    for group in ["detuned", "tuned"]:
        header = data["probe_centers_nm_" + group]
        centers = [c / w for w in header]
        freq_ranges[group] = [min(centers), max(centers)]
        scans = data["probe_scan_extents_nm_" + group]
        observed_ranges[group] = [min(v[0] for v in scans), max(v[1] for v in scans)]
        outside[group] = [i for i, (w, interval) in enumerate(zip(header, scans), 1)
                          if not interval[0] <= w <= interval[1]]
    support_gap = c / observed_ranges["detuned"][1] - c / observed_ranges["tuned"][0]
    most_favourable_ratio = observed_ranges["detuned"][1] / observed_ranges["tuned"][0]
    cold_peak = measured["detuned"]["lines"]["beta+gamma"]["measured_peak_MHz"]
    hot_peak = measured["tuned"]["lines"]["beta+gamma"]["measured_peak_MHz"]
    return {
        "fig2_optical_minima_GHz": freq_o,
        "fig2_tuned_direct_minima_splitting_GHz": split,
        "fig2_min_any_center_displacement_GHz":
            min(abs(f - freq_o["detuned"][0]) for f in freq_o["tuned"]),
        "fig4_linear_mechanical_MHz": dict(zip(LABELS, mechanical)),
        "fig5_distinct_second_order_readouts": measured,
        "fig5d_scan": areas,
        "ratio_of_separate_sampled_area_maxima_raw": areas["tuned"]["peak_area"] / areas["detuned"]["peak_area"],
        "frequency_only_scattering_transfer_GHz": {
            "detuned_intermediate_beta": beta, "detuned_intermediate_gamma": gamma,
            "tuned_first_intermediate": first, "tuned_final": second,
            "tuned_product_best": two_pole,
            "product_prediction_step": 0.00001,
            "observed_detuned_minus_first": test_d["detuned"] - beta,
            "observed_tuned_minus_product_best": test_d["tuned"] - two_pole,
            "product_relative_power_at_observed_tuned": line_power(test_d["tuned"]) / line_power(two_pole),
            "tuned_control_shift_observed": test_d["tuned"] - test_d["detuned"]
        },
        "absolute_fig5_probe_header_GHz_by_configuration": freq_ranges,
        "raw_probe_header_outside_own_scan": outside,
        "union_of_15_probe_scans_envelope_nm": observed_ranges,
        "minimum_between_any_recorded_probe_frequencies_GHz": support_gap,
        "conditional_common_scale_sensitivity_for_beta_gamma_sum": {
            "largest_allowed_optical_hot_to_cold_ratio": most_favourable_ratio,
            "largest_allowed_sum_frequency_change_MHz": (most_favourable_ratio - 1) * cold_peak,
            "observed_sum_bin_change_MHz": hot_peak - cold_peak,
            "equal_center_bias_each_spectrum_needed_MHz":
                (hot_peak - most_favourable_ratio * cold_peak) / (1 + most_favourable_ratio)
        },
        "min_recorded_header_separation_between_scans_GHz":
            freq_ranges["detuned"][0] - freq_ranges["tuned"][1]
    }


def equal(left, right):
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
    return math.isclose(left, right, rel_tol=1e-11, abs_tol=1e-26)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, help="Check or re-extract published numerical data.")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    config = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    evidence = HERE / "source_points.json"
    if args.archive:
        data = read_data_archive(args.archive, config)
        if args.check:
            assert data == json.loads(evidence.read_text(encoding="utf-8"))
        else:
            evidence.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    else:
        data = json.loads(evidence.read_text(encoding="utf-8"))
    result = calculate(data, config)
    assert 5 < result["fig2_tuned_direct_minima_splitting_GHz"] < 6
    assert result["min_recorded_header_separation_between_scans_GHz"] > 25
    for group in ["detuned", "tuned"]:
        assert result["fig5d_scan"][group]["n_sampled_detunings"] == 15
    path = HERE / "results.json"
    if args.check:
        assert equal(result, json.loads(path.read_text(encoding="utf-8")))
        print("3744 OK")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
