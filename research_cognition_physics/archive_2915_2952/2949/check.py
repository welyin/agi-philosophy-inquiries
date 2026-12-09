"""First-order source phase and source impulse, with a second integration and a finite tolerance."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def trajectory_integrals(cell, order, midpoint=False):
    T = cell["T_s"]
    if midpoint:
        nodes_per_half = 32768
        t = (np.arange(2 * nodes_per_half) + 0.5) * T / nodes_per_half
        weights = np.full_like(t, T / nodes_per_half)
    else:
        x, w = np.polynomial.legendre.leggauss(96)
        t = np.concatenate([1 + x, 3 + x]) * T / 2
        weights = np.tile(w, 2) * T / 2
    R = cell["R_m"]
    k = 2 * math.pi / cell["lambda_m"]
    speed = order * k * cell["hbar_Js"] / cell["atom_mass_kg"]
    h = cell["unperturbed_lower_apex_m"]
    base = h - cell["g_m_s2"] * (t - T)**2 / 2
    arm_displacements = (speed * np.minimum(t, T), speed * np.maximum(t - T, 0))
    phi = derivative = pointlike = 0.0
    for z_source, source_sign in zip(cell["source_positions_m"], (1, -1)):
        for baseline, cloud_sign in ((0, -1), (cell["baseline_m"], 1)):
            z0 = base + baseline - z_source
            z_up, z_low = [z0 + displacement for displacement in arm_displacements]
            sign = source_sign * cloud_sign
            u, l = np.hypot(R, z_up), np.hypot(R, z_low)
            phi += sign * (weights @ (1/u - 1/l))
            derivative += sign * (weights @ (z_up / u**3 - z_low / l**3))
            # First derivative at zero optical kick, continued linearly to this order.
            pointlike -= sign * (weights @ (z0 / np.hypot(R, z0)**3 *
                                             (arm_displacements[0] - arm_displacements[1])))
    scale = cell["M_kg"] * cell["G_SI"] * cell["atom_mass_kg"] / cell["hbar_Js"]
    return [phi * scale, derivative * scale, pointlike * scale]


def results(config):
    c = config["prospective_ring"]
    budget = config["engineering_budget"]
    rows = {}
    for order in c["recoil_orders"]:
        val = trajectory_integrals(c, order)
        dense = trajectory_integrals(c, order, midpoint=True)
        assert np.max(np.abs(np.subtract(val, dense))) < 1e-6
        rows[str(order)] = dict(zip(("phase_rad", "dphase_dZ_rad_m", "zero_kick_linear_phase_rad"), val))
        rows[str(order)]["signed_source_impulse_double_difference_Ns"] = c["hbar_Js"] * val[1]
    # Eight arm terms over 2T, bound the first derivatives of the inverse distance.
    R = c["R_m"] - budget["ring_radius_error_m"]
    GM = c["G_SI"] * c["M_kg"]
    pref = 16 * c["T_s"] * GM * c["atom_mass_kg"] / c["hbar_Js"]
    rate = budget["mass_times_G_relative_error"]
    clock = budget["fractional_clock_scale_error"]
    scale_error = pref / R * (rate + clock + rate * clock)
    shape_error = pref * (1 + rate) * (1 + clock) / R**2 * (
        budget["aggregate_path_to_ring_axial_error_m"] + budget["ring_radius_error_m"])
    vmax = c["g_m_s2"] * c["T_s"] + (max(c["recoil_orders"]) * 2 * math.pi / c["lambda_m"] *
                                        c["hbar_Js"] / c["atom_mass_kg"])
    second_derivative_bound = 2 * vmax**2 / R**3 + c["g_m_s2"] / R**2
    integration_error = pref * second_derivative_bound * (c["T_s"] / 32768)**2 / 24 + 1e-6
    halfwidth = shape_error + scale_error + integration_error + budget["maximum_joint_residual_phase_rad"]
    reference, final = [rows[str(c[k])]["phase_rad"] for k in ("calibration_order","held_out_order")]
    ratio = c["held_out_order"] / c["calibration_order"]
    assert reference - halfwidth > 0 and final + halfwidth < 0
    assert ratio * (reference - halfwidth) > final + halfwidth
    p = config["experiment"]
    exp = p["settings_for_reported_phase"]
    phase_scale = exp["n"] * (2*math.pi / c["lambda_m"]) * exp["baseline_m"] * exp["T_s"]**2
    return {"ring": rows, "quadrature_halfwidth_rad": integration_error, "shape_halfwidth_rad": shape_error,
            "scale_halfwidth_rad": scale_error, "phase_halfwidth_rad": halfwidth,
            "linear_model_trained_at_first_predicted_held_out_rad": ratio * reference,
            "ratio_of_two_signed_finite_recoil_phases": final / reference,
            "minimal_gap_with_linear_training_and_readout_rad": ratio * reference - final - (ratio + 1)*halfwidth,
            "published_setting_approx_gradient_noise_as_phase_rad": phase_scale * p["gradient_resolution_per_shot_per_s2"]}


def verify(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            verify(a[k], b[k])
    else:
        assert math.isclose(a, b, rel_tol=2e-11, abs_tol=1e-39), (a, b)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--check", action="store_true")
    args = ap.parse_args()
    result = results(json.loads((HERE / "inputs.json").read_bytes()))
    target = HERE / "results.json"
    if args.write:
        target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    else:
        verify(result, json.loads(target.read_bytes()))
        print("2949 finite-recoil phase, source-translation impulse and joint tolerance checked.")
