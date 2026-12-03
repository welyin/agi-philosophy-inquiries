"""A finite running shutter, two paid energy sectors and the common phase."""
import argparse
from fractions import Fraction
import hashlib
import json
from math import cos, hypot, pi, sin, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
HOP = CFG["clock_hop_over_g"]
BIAS = CFG["interaction_diagonal_over_g"]
TIME = CFG["deadline_g_tau_a"]
PAGE = np.diag([0., 1., 0.])
LINE = np.diag([HOP, HOP], 1) + np.diag([HOP, HOP], -1)


def round_value(x):
    return round(float(x), 12)


def response(w):
    h = hypot(sqrt(2.) * HOP, w / 2.)
    center = np.exp(-1j * w * TIME / 2.) * (cos(h * TIME) + 1j * w * sin(h * TIME) / (2. * h))
    return (center - 1.) / 2.


def first_column(H, column):
    energies, vecs = np.linalg.eigh(H)
    return vecs @ (np.exp(-1j * TIME * energies) * vecs[column].conj())


def run_sector(sign):
    # Actual joint (address, work-level) basis A0,A1,A2,B0,B1,B2.
    z = np.diag([1., 1., 1., -1., -1., -1.])
    x = np.zeros((6, 6))
    for level in (1, 2):
        x[level, level + 2] = x[level + 2, level] = 1.
    # Ignore the common A energy. Unit here is the observed battery gap.
    h_cash = np.diag([0., 1., 2., 1., 2., 3.])
    assert np.array_equal(x @ h_cash, h_cash @ x)
    start, end = (1, 3) if sign == 1 else (4, 2)
    outputs = []
    after_meter = []
    for arm in (0, 1):
        charge_contact = BIAS * z + arm * x
        H = np.kron(LINE, np.eye(6)) + np.kron(PAGE, charge_contact)
        assert np.max(abs(H @ np.kron(np.eye(3), h_cash) - np.kron(np.eye(3), h_cash) @ H)) < 1e-14
        psi = first_column(H, start)
        assert abs(np.vdot(psi, H @ psi)) < 1e-12
        reduced = psi.reshape(3, 6)[:, [start, end]]
        assert abs(np.linalg.norm(reduced) - 1.) < 3e-14
        outputs.append(reduced)
        # Dephase only in page and both energy labels, not in the flag.
        after_meter.append(float(abs(psi) ** 2 @ H.diagonal()))
    off, on = outputs
    rate = (abs(off) ** 2 + abs(on) ** 2).sum(axis=1) / 2
    assert np.isclose(rate.sum(), 1)
    b = response(sign * BIAS)
    r = hypot(1., BIAS)
    f = response(r)
    v = complex(f.real, sign * BIAS * f.imag / r)
    tr = complex(0., f.imag / r)
    assert np.allclose([off[2, 0], on[2, 0], on[2, 1]], [b, v, tr], atol=2e-14)
    joint = np.vdot(off[2], on[2])
    assert abs(joint - b.conjugate() * v) < 1e-13
    # Include all returned and unreturned material; each changed work label is unique.
    moved_all = .5 * float(np.sum(abs(on[:, 1]) ** 2))
    return {
        "clock_L_M_R": list(map(round_value, rate)),
        "R_given_bypass": round_value(abs(b) ** 2),
        "R_given_authorized": round_value(abs(v) ** 2 + abs(tr) ** 2),
        "R_and_transfer_given_authorized": round_value(abs(tr) ** 2),
        "R_and_transfer_per_launch": round_value(abs(tr) ** 2 / 2),
        "transfer_probability_given_R_and_authorized": round_value(abs(tr) ** 2 / (abs(v) ** 2 + abs(tr) ** 2)),
        "transfer_any_page_per_launch": round_value(moved_all),
        "work_energy_change_in_steps_all_pages": round_value(-sign * moved_all),
        "R_X_and_Y_parity_per_launch": list(map(round_value, [joint.real, joint.imag])),
        "X_and_Y_parity_given_R": list(map(round_value, [joint.real / rate[2], joint.imag / rate[2]])),
        "R_amplitudes_bypass_survive_transfer_ReIm": [[round_value(c.real), round_value(c.imag)] for c in (b, v, tr)],
        "nonselective_page_address_meter_mean_work_in_g": round_value(sum(after_meter) / 2),
    }


def run():
    old = json.loads((HERE / CFG["clock_and_cells"]).read_bytes())
    source = json.loads((HERE / CFG["source"]).read_bytes())
    both = [run_sector(s) for s in CFG["signed_preparations"]]
    assert abs(both[0]["R_X_and_Y_parity_per_launch"][1] + both[1]["R_X_and_Y_parity_per_launch"][1]) < 1e-11
    gap = old["static"]["one_grid_energy_KG"]
    k = old["static"]["K"]
    work = old["detuned"]["work_per_a_to_b_in_inner_units_KG"]
    assert abs(work - (k - 1.) * gap) < 1e-12
    g = pi / (2. * old["detuned"]["pi_over_2g_inner_KG_time"])
    both_ready = old["static"]["probability_per_two_independent_44_preparations"]
    branch = old["retuned"]["correct_Tolman_product_exchange"]["uphill"]
    p = old["assisted"]["upper_a"]
    assert abs(branch - p * (1. - p)) < 1e-12
    ghz_anc = Fraction(source["four_birth_protected_archives"]["previous_heat_history_only"]["ghz_and_parent_return_by_8_extra_births"])
    ready = float(ghz_anc) * both_ready * p * (1. - p)
    h = CFG["half_errors_in_g"]
    norm = sqrt(2.) * HOP + hypot(1., BIAS)
    delta = sqrt(2.) * h["clock_hop"] + sum(h[key] for key in h if key != "clock_hop")
    sig = CFG["clock_rms_g_tau"]
    one_err = 2 * (TIME * delta + (norm + delta) * sig) + CFG["flag_phase_error_rad"]
    gap_y = 2 * abs(both[0]["R_X_and_Y_parity_per_launch"][1])
    w = CFG["ramsey_omega_over_g"]
    er = CFG["extended_calibration_half_errors"]
    residual = er["local_gap_a_KG"] + (k + er["K"]) * er["local_gap_b_KG"] + gap * er["K"] + er["battery_step_KG"]
    assert residual <= g * h["two_site_and_battery_residual"] and gap_y > 2 * one_err
    return {
        "round": 2398, "a_excited": both[0], "b_excited": both[1],
        "a_normalized_physical_scale": {
            "lapse_ratio": k, "end_local_gap_KG": gap, "work_step_KG": work,
            "g_KG": round_value(g), "deadline_a_KG_inverse": round_value(TIME / g),
            "deadline_b_KG_inverse": round_value(k * TIME / g),
            "old_K_half_error_alone_in_g": round_value(gap * 1e-6 / g),
            "new_residual_budget_fraction_of_g": round_value(residual / g),
            "ramsey_mean_above_lower_energy_KG": round_value(w * g / 2.),
        },
        "error_certificate": {
            "H_norm_bound_over_g": round_value(norm), "H_error_bound_over_g": round_value(delta),
            "one_minus_ramsey_cosine_max": round_value(2. * (w * sig / pi) ** 2),
            "required_alias_free_half_interval_in_g_time": round_value(pi / w),
            "per_sample_mean_parity_half_error": round_value(one_err),
            "signed_two_sample_gap_ideal": round_value(gap_y),
            "signed_two_sample_gap_minimum": round_value(gap_y - 2. * one_err),
        },
        "from_two_old_44_preparations_fixed_named_orientation": {
            "cell_filter_and_parent_GHZ_return": round_value(ready),
            "joint_R_and_transfer": round_value(ready * both[0]["R_and_transfer_per_launch"]),
            "Y_unnormalized_abs": round_value(ready * abs(both[0]["R_X_and_Y_parity_per_launch"][1])),
            "other_clocks_and_hardware_conditioned_ready": True,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(run(), ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    target = HERE / "results.json"
    if args.check:
        if target.read_bytes() != data:
            raise SystemExit("2398 frozen results mismatch")
    else:
        with target.open("xb") as stream:
            stream.write(data)
    print("2398", hashlib.sha256(data).hexdigest()[:12])
