"""Reproduce continuum release predictions; no extraction from plotted data."""
from pathlib import Path
import argparse
import json
import math

import numpy as np


HERE = Path(__file__).resolve().parent


def zero_detuning(inputs):
    paper = inputs["observations"]
    method = inputs["method"]
    times = inputs["release_readouts"]["selected_times_ms"]
    mass = method["isotope_mass_u"] * method["atomic_mass_kg"]
    ef = method["typical_EF_over_kB_microkelvin"] * 1e-6 * method["kB_J_per_K"]
    groups = paper["energy_rows_total_gradient_over_EF_at_resonance"] + [paper["control_total_gradient_over_EF"]]
    omega = 2 * math.pi * method["magnetic_frequency_Hz"]
    eta = inputs["release_readouts"]["assumed_directional_error"]
    # Units: m²/s² times ms² becomes square micrometers after multiplying by 10^6.
    # Paper's energy label includes both the optical well and the bias field.
    # Conditional illustration at a fixed initial aspect; actual shots require
    # the measured initial moments and the full optical gradient profile.
    radii = np.asarray(paper["trap_aspect_xyz"])
    frequencies = np.asarray(method["typical_optical_frequencies_Hz"])
    q_opt = np.sum((radii * frequencies) ** 2)
    a0 = radii[1] ** 2 + radii[2] ** 2 - 2 * radii[0] ** 2
    fields = [paper["nominal_resonance_G"]] * (len(groups) - 1) + [paper["free_zero_crossing_G"]]
    fractions = [q_opt / (q_opt + a0 * method["magnetic_frequency_Hz"] ** 2 * field / fields[0])
                 for field in fields]
    areas = {str(total): [total * fraction * ef / mass * t ** 2 * 1e6 for t in times]
             for total, fraction in zip(groups, fractions)}
    bounds = [eta * (omega * t * 1e-3) ** 2 / 3 for t in times]
    return {"predicted_normalized_tau_squared_ms2": [t * t for t in times],
            "initial_to_final_time_trace_ratio": (times[-1] / times[0]) ** 2,
            "published_fourth_to_first_total_gradient_ratio_per_sample_EF": groups[3] / groups[0],
            "illustrative_Qopt_over_total_at_834_and_528_G": [fractions[0], fractions[-1]],
            "typical_EF_per_mass_m2_per_s2": ef / mass,
            "illustrative_postrelease_field_corrected_radius_change_um2": areas,
            "normalized_magnetic_subtraction_error_bound_for_assumed_angular_budget": bounds,
            "max_pole_shift_over_published_bulk_alpha_width": paper["estimated_maximum_pole_shift_in_bulk_alpha"]
                                                              / paper["reported_bulk_alpha_width"]}


def response_kernel(s, quadrature):
    # Stable expression sqrt(1+s²)-1 = s²/[1+sqrt(1+s²)].
    closed_form = 2 * (math.asinh(s) / s - 1 / (1 + math.hypot(1, s))) - 1
    x, w = quadrature
    t = (1 + x) / 2
    direct = float(w @ ((1 - t) * (1 / np.sqrt(1 + (s * t) ** 2) - 1)))
    assert abs(direct - closed_form) < 1e-14
    return closed_form


def isotropic(inputs):
    case = inputs["isotropic_test"]
    quad = np.polynomial.legendre.leggauss(64)
    rows = []
    for s in case["s_values"]:
        g = response_kernel(s, quad)
        brackets = []
        for z in case["contact_over_Q_detunings"]:
            center = 1 + z * g
            amplitude_model_bound = abs(z) * case["delta_contact_change_over_unitary_initial_contact"]
            hw = amplitude_model_bound + case["normalized_readout_error"]
            brackets.append({"z": z, "center": center, "width": hw, "range": [center - hw, center + hw]})
        rows.append({"s": s, "linear_coefficient": g, "predictions": brackets,
                     "signed_gap_between_negative_and_positive_detunings":
                         brackets[0]["range"][0] - brackets[-1]["range"][1]})
    assert rows[0]["signed_gap_between_negative_and_positive_detunings"] < 0
    assert rows[-1]["signed_gap_between_negative_and_positive_detunings"] > 0
    return rows


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for u, v in zip(a, b):
            compare(u, v)
    else:
        assert math.isclose(a, b, rel_tol=2e-11, abs_tol=2e-13), (a, b)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = ap.parse_args()
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    results = {"release": zero_detuning(cfg), "isotropic_finite_detuning": isotropic(cfg)}
    target = HERE / "results.json"
    if args.write:
        target.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        compare(results, json.loads(target.read_bytes()))
        print("2946 release trace, apparatus correction, and isotropic contact response verified")

