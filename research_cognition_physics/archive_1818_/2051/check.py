"""Recompute the transfer, leakage and held-out receiver predictions of round 2051."""

import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def close(left, right):
    np.testing.assert_allclose(left, right, rtol=0, atol=2e-11)


def saturating_kraus(p0, p1, direction):
    """A CPTP population channel attaining the adverse coherence on a chosen axis."""
    stay = np.diag([math.sqrt(p0), math.sqrt(p1)])
    flip = np.array([[0, -cmath.exp(-2j * direction) * math.sqrt(1-p1)],
                     [math.sqrt(1-p0), 0]])
    close(stay.conj().T @ stay + flip.conj().T @ flip, np.eye(2))
    return [stay, flip]


def apply_channel(operators, state):
    return sum(op @ state @ op.conj().T for op in operators)


def direction_score(operators, direction):
    """Full-denominator correct, wrong, and outside-code rates for the equiprobable pair."""
    axis = np.array([[0, cmath.exp(-1j * direction)], [cmath.exp(1j * direction), 0]])
    correct = wrong = 0.0
    for sign in (-1, 1):
        source = (np.eye(2) + sign * axis) / 2
        target = apply_channel(operators, source)[:2, :2]
        correct += np.trace(source @ target).real / 2
        wrong += np.trace((np.eye(2)-source) @ target).real / 2
    return correct, wrong, 1 - correct - wrong


def check_equatorial_identity(operators, direction):
    overlap = sum(abs(np.trace(op[:2, :2]))**2 for op in operators) / 4
    surviving = sum(np.linalg.norm(op[:2, :2])**2 for op in operators) / 2
    c = sum(op[0, 0] * op[1, 1].conjugate() for op in operators).real
    observed = np.mean([direction_score(operators, theta)
                        for theta in (direction, direction + math.pi/2)], axis=0)
    close(observed, [(surviving+c)/2, (surviving-c)/2, 1-surviving])
    return overlap


def sharp_bound(overlap, p1):
    least_p0 = (2*math.sqrt(overlap) - math.sqrt(p1))**2
    assert p1 < least_p0 <= 1 and 4*overlap > 1+p1
    return least_p0, math.sqrt(least_p0*p1) - math.sqrt((1-least_p0)*(1-p1))


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(val) for key, val in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    if isinstance(value, float):
        return round(value, 10)
    return value


def calculate(d):
    fid = d["process_identity_overlap"]
    scan = d["excitation_scan_end_population"]
    c0, cx, cy, cz = d["chi_diagonal"]
    close(c0, fid)
    route = math.radians(d["design_pair_azimuth_degrees"][0])
    close(math.radians(d["design_pair_azimuth_degrees"][1]), route + math.pi/2)
    trace = c0+cx+cy+cz
    interference = c0-cz
    p0 = c0+cz+2*d["chi_IZ_real"]
    p1 = c0+cz-2*d["chi_IZ_real"]
    close(p0+p1+2*interference, 4*fid)
    leak_sum = 2*(1-trace)
    le = [max(0, leak_sum-(1-p0)), min(1-p1, leak_sum)]
    assert 0 <= le[0] <= le[1] <= 1-p1
    g_click, e_click, f_click = d["receiver_raw_e_given_g_e_f"]
    ghz_a, ghz_b = d["ge_GHz_A_B"]
    fg_b = 2*ghz_b+d["anharmonic_GHz_A_B"][1]
    least_p0, contrast_min = sharp_bound(fid, scan)
    for phase in (0.0, route, 1.74):
        ops = saturating_kraus(least_p0, scan, phase)
        ok, wrong, lost = direction_score(ops, phase)
        close([ok-wrong, lost], [contrast_min, 0])
        close(check_equatorial_identity(ops, phase), fid)
    # Nontrivial output leakage with kets left outside the logical two levels.
    ops = saturating_kraus(.965, .69, .74)
    dilation = [np.diag([1.0, math.sqrt(.94), 0])[:, :2],
                np.array([[0, 0], [0, 0], [0, math.sqrt(.06)]])]
    check_equatorial_identity([m @ op for m in dilation for op in ops], route)
    # All input-dependent receiving energies survive complete dephasing at the output.
    projectors = [np.diag([1, 0]), np.diag([0, 1])]
    dephased_ops = [proj @ op for proj in projectors for op in ops]
    for source in (np.diag([1., 0.]), np.diag([0., 1.]), np.array([[.5, .5j], [-.5j, .5]])):
        original = apply_channel(ops, source)
        dephased = apply_channel(dephased_ops, source)
        close(np.diag(original), np.diag(dephased))
        close(dephased[0, 1], 0)
    correct, wrong, _ = direction_score(dephased_ops, route)
    close(correct, wrong)
    return rounded({
        "process_table_logical_weight_for_mixed_input": trace,
        "ground_and_excited_correct_given_ground_and_excited": [p0, p1],
        "scan_minus_QPT_excited_fraction": scan-p1,
        "roundoff_only_halfwidth_on_p1_from_table": 4*d["printed_probability_roundoff_of_four_decimal_chi_terms"],
        "two_orthogonal_equatorial_axes_mean_contrast": interference,
        "four_held_out_inputs_correct_wrong_leak": [(trace+interference)/2, (trace-interference)/2, 1-trace],
        "one_equator_contrast_lower_from_I_Z_rows": interference-math.sqrt((1-p0)*(1-p1)),
        "one_equator_contrast_sharp_lower_from_scan_and_F_only": contrast_min,
        "ground_retention_sharp_lower_from_scan_and_F_only": least_p0,
        "lower_at_F_minus_printed_width_with_fixed_scan": list(sharp_bound(fid-d["process_identity_printed_width"], scan)),
        "leak_given_excited_range_from_I_Z_and_trace": le,
        "raw_e_click_given_excited_range": [e_click*p1+g_click*(1-p1-loss)+f_click*loss for loss in le],
        "mean_final_B_above_ground_over_h_GHz_given_excited_range": [ghz_b*p1+fg_b*loss for loss in le],
        "conditional_line_transmission_times_absorption": (1-d["loss"])*d["absorption"],
        "ideal_B_minus_initial_A_logical_energy_over_h_GHz": ghz_b-ghz_a,
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    inp = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    data = (json.dumps(calculate(inp), indent=2) + "\n").encode()
    file = HERE / "results.json"
    if ap.parse_args().check:
        assert file.read_bytes() == data
    else:
        file.write_bytes(data)
    print("2051 verified", hashlib.sha256(data).hexdigest()[:12])
