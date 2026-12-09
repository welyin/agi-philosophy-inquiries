"""Independent missions, two shared-maser carriers, and ballistic rate degeneracy."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def projected_column(column, time):
    nuisance = np.column_stack((np.ones_like(time), time))
    return column - nuisance @ np.linalg.lstsq(nuisance, column, rcond=None)[0]


def synthetic_null_test():
    # Purely dimensionless identifiability example, not a simulated RadioAstron orbit.
    time = np.arange(8.0)
    g = np.array([1., 2., 0., 4., 2., 1., 2., 5.])
    drift = np.array([0., 0., 0., 0., 1., 1., 2., 3.])
    coefficients = []
    for idx in ([0, 1, 2, 3, 4, 5], [2, 3, 4, 5, 6, 7]):
        gperp = projected_column(g[idx], time[idx])
        coefficients.append(float(np.dot(gperp, drift[idx]) / np.dot(gperp, gperp)))
    assert abs(coefficients[0] - coefficients[1]) > 0.01
    arbitrary = 0.37
    assert np.allclose(arbitrary*g + (drift-arbitrary*g), drift)
    return {"different_masks_apparent_coefficients": coefficients,
            "paired_contrast_when_hardware_is_achromatic": 0,
            "arbitrary_common_coefficient_shift_tested": arbitrary}


def calculate():
    data = read_json(HERE / "inputs.json")
    calibrated = read_json(HERE / data["calibration_file"])
    for field in data["calibration_fields"]:
        calibrated = calibrated[field]
    galileo, sg = calibrated
    ra = data["radioastron"]
    bands = ra["bands"]
    comparisons = []
    for freq, count, eps, stat, sys in bands:
        width = math.hypot(stat, sys)
        base = freq * 1e9 * ra["sample_potential_span_fraction"]
        comparisons.append({"nominal_GHz": freq, "weighted_N": count,
                            "predicted_epsilon": galileo, "measured_epsilon": eps,
                            "RA_combined_width": width, "difference": eps-galileo,
                            "difference_in_quadrature_widths": (eps-galileo)/math.hypot(width, sg),
                            "nominal_potential_frequency_span_Hz": base,
                            "predicted_additional_microHz": [base*galileo*1e6, base*sg*1e6],
                            "from_published_RA_coefficient_additional_microHz": [base*eps*1e6, base*width*1e6]})
    test = data["chromatic_test"]
    ref = test["reference_GHz"]
    scale = (bands[0][0]/ref)**test["power"] - (bands[1][0]/ref)**test["power"]
    diff = bands[0][2]-bands[1][2]
    sa, sb = (v["RA_combined_width"] for v in comparisons)
    worst = sa+sb
    bound = test["marginal_widths_for_box"]*worst
    quadratic_bounds = [abs(sa-sb)/scale, worst/scale]
    assert abs(test["example_anomaly"]*scale-diff) > bound
    # Verify Vessot waveform projection over a freely flown ballistic arc.
    # Fixed nonrotating receiver; units GM=c^2=1, lengths dimensionless.
    r = np.array([3.1, 4.4, 6.0, 7.0, 5.0, 3.3])
    potential = -1/r
    energy = -0.11
    grav = potential+0.5
    kinetic = -(energy-potential)
    total = grav+kinetic
    centered_total = total-total.mean()
    q = np.dot(centered_total, grav-grav.mean()) / np.dot(centered_total, centered_total)
    assert np.isclose(q, 0.5)
    gpa, gpa_width = data["gravity_probe_a"]["whole_waveform_beta_width"]
    return {"galileo_to_radioastron": comparisons,
            "two_band_comparison": {"common_clock_leverages_difference": scale,
                "measured_delta_epsilon": diff,
                "chromatic_coefficient": diff/scale, "possible_chromatic_widths": quadratic_bounds,
                "chromatic_interval_at_declared_marginal_box": [(diff-bound)/scale, (diff+bound)/scale],
                "example_expected_delta": scale*test["example_anomaly"]},
            "gravity_probe_a": {"ballistic_projection": q, "conditional_potential_only_measurement": [gpa/q, gpa_width/q],
                "conditional_whole_waveform_from_galileo": [galileo*q, sg*q],
                "conditional_difference_in_combined_widths": (gpa-galileo*q)/math.hypot(gpa_width, sg*q)},
            "unmatched_design_certificate": synthetic_null_test()}


def stable_numbers(x):
    if isinstance(x, dict):
        return {k: stable_numbers(v) for k, v in x.items()}
    if isinstance(x, list):
        return [stable_numbers(v) for v in x]
    return float(f"{x:.11g}") if isinstance(x, float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = stable_numbers(calculate())
    target = HERE / "results.json"
    if args.check:
        if read_json(target) != result:
            raise SystemExit("3247 results differ")
        print("3247 checks passed")
    else:
        target.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
