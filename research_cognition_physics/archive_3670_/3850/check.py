"""Murch et al. 2008. Independent recomputation of a normalized loss calorimeter."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
P = I["optics_MHz_over_2pi"]
C = P["g0"] ** 2 / (2 * P["kappa_amplitude"] * P["Gamma_atomic_halfwidth"])


def broadening(d, mesh=4096):
    # x in rms Gaussian widths. The ratio accounts for the number of probe
    # photons actually present at each realization of the detuning.
    x = np.linspace(-10.0, 10.0, mesh + 1)
    weight = np.exp(-x**2 / 2)
    weight[[0, -1]] *= 0.5
    detuning = d + P["technical_detuning_rms"] * x
    kappa = P["kappa_amplitude"]
    exposed = weight / (1 + (detuning / kappa)**2)
    susceptibility = 1 / (1 + ((detuning - P["axial"]) / kappa)**2)
    return float(np.sum(exposed * susceptibility) / np.sum(exposed))


def derive():
    reference = I["published_checks"]
    nominal_seconds = 2 / (2 * math.pi * P["kappa_amplitude"] * 1e6)
    peak, error = reference["total_heating_over_free"]
    center_response = broadening(0)
    predicted = 1 + C * center_response
    measured_amplitude = (peak - 1) / (predicted - 1)
    x0, x4, y0, y40 = I["fig3_axes_x0_xplus4_y0_y40"]
    rows = []
    for xp, yt, yb in I["fig3_xpoint_ycap_top_ycap_bottom_pdf_points"]:
        d = 4 * (xp - x0) / (x4 - x0)
        r = 40 * (y0 - (yt + yb) / 2) / (y0 - y40)
        er = 20 * (yb - yt) / (y0 - y40)
        q = broadening(d)
        assert abs(broadening(d, 2048) - q) < 5e-13
        rows.append({"detuning_MHz": d, "published_ratio_from_caps": r,
                     "statistical_bar": er, "predicted_ratio": 1 + C*q})
    bands = I["all_point_bands_abs_detuning_MHz"]
    groups = {"central": [row for row in rows if abs(row["detuning_MHz"]) <= bands["central_max"]],
              "outer": [row for row in rows if abs(row["detuning_MHz"]) >= bands["outer_min"]]}
    summaries = {}
    for name, selected in groups.items():
        summaries[name] = {"count": len(selected), "measured_mean": float(np.mean(
            [r["published_ratio_from_caps"] for r in selected])), "predicted_mean": float(np.mean(
            [r["predicted_ratio"] for r in selected]))}

    a, b, c, d = I["fig2inset_axes_x0_x80_y0_y80"]
    xy = np.array(I["fig2inset_marker_xy_pdf_points"])
    n_optical = 80 * (xy[:, 0] - a) / (b - a)
    n_absorption = 80 * (c - xy[:, 1]) / (c - d)
    displacement = n_absorption - n_optical
    cal = I["calibration"]
    cal_shift = cal["N_initial_near_approx"] * P["g0"]**2 / (2 * cal["atom_cavity_detuning_near_GHz"] * 1000)
    far, far_error = reference["far_apparent_heating_over_free"]
    far_pred = 1 + C * broadening(cal["dressed_probe_detuning_far_MHz"])
    return {
        "C_from_independent_optics": C,
        "phase_averaged_initial_cavity_shift_MHz": cal_shift,
        "fig2_inset_optical_N_vs_absorption_N": {
            "both_in_thousands": np.column_stack((n_optical, n_absorption)).tolist(),
            "median_absorption_over_optical": float(np.median(n_absorption / n_optical)),
            "rms_to_fixed_unit_slope_in_thousands": float(np.sqrt(np.mean(displacement**2))),
            "mean_absorption_minus_optical_in_thousands": float(np.mean(displacement)),
        },
        "fig3_per_photon_calorimetry": {
            "photon_weighted_reduction_on_resonance": center_response,
            "normalized_near_rate": predicted,
            "using_published_rounded_0p7_and_C52": 1 + .7 * 52,
            "observed_near": [peak, error],
            "predicted_minus_measured_divided_by_published_width": (predicted - peak) / error,
            "fig3_all_points": rows, "fig3_bands": summaries,
            "central_over_outer_ratio_observed": summaries["central"]["measured_mean"] / summaries["outer"]["measured_mean"],
            "central_over_outer_ratio_predicted": summaries["central"]["predicted_mean"] / summaries["outer"]["predicted_mean"],
            "normalized_far_diffusion_prediction": far_pred, "far_apparent_loss_as_heat": [far, far_error],
            "far_no_other_sources_residual_in_published_widths": (far - far_pred) / far_error,
        },
        "same_peak_not_a_second_measurement": {
            "linewidth_predicted_ideal_spectrum_per_photon_s": nominal_seconds,
            "author_inferred_spectrum_per_photon_s": reference["peak_inferred_noise_per_photon_s"],
            "direct_inversion_using_registered_ratio_and_width_s": [
                measured_amplitude * nominal_seconds, error / (predicted - 1) * nominal_seconds],
        }
    }


def verify_source(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == I["pdf_sha256"]
    import pdfplumber  # Only required by the optional source-PDF audit.
    with pdfplumber.open(path) as document:
        page = document.pages[2]
        marks = [v for v in page.curves if v["fill"] and 350 < v["x0"] < 520
                 and 60 < v["top"] < 153 and 3 < v["height"] < 3.5]
        caps = [v for v in page.lines if v["height"] == 0 and 3.7 < v["width"] < 4.05
                and v["linewidth"] == .45 and tuple(v["stroking_color"]) == (0., 0., 0., 1.)]
        found = []
        for mark in sorted(marks, key=lambda v: v["x0"]):
            cx = (mark["x0"] + mark["x1"]) / 2
            cy = (mark["top"] + mark["bottom"]) / 2
            pair = [v for v in caps if abs((v["x0"] + v["x1"]) / 2 - cx) < .4
                    and abs(v["top"] - cy) < 15]
            assert len(pair) == 2
            found.append([sum(v["x0"] + v["x1"] for v in pair) / 4,
                          min(v["top"] for v in pair), max(v["top"] for v in pair)])
        np.testing.assert_allclose(found, I["fig3_xpoint_ycap_top_ycap_bottom_pdf_points"], atol=.0001, rtol=0)
        dots = sorted(((v["x0"] + v["x1"]) / 2, (v["top"] + v["bottom"]) / 2)
                      for v in page.curves if v["fill"] and 204 < v["x0"] < 252
                      and 149 < v["top"] < 184 and 1.4 < v["width"] < 1.6)
        np.testing.assert_allclose(dots, I["fig2inset_marker_xy_pdf_points"], atol=.0001, rtol=0)


def matches(actual, old):
    if isinstance(actual, dict):
        return actual.keys() == old.keys() and all(matches(v, old[k]) for k, v in actual.items())
    if isinstance(actual, list):
        return len(actual) == len(old) and all(matches(a, b) for a, b in zip(actual, old))
    return math.isclose(actual, old, abs_tol=1e-15, rel_tol=1e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source-pdf", type=Path)
    args = parser.parse_args()
    if args.source_pdf:
        verify_source(args.source_pdf)
    result = derive()
    output = HERE / "results.json"
    if args.check:
        assert matches(result, json.loads(output.read_text(encoding="utf8")))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("3850 static readout and backaction-heating audit verified")
