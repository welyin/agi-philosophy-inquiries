"""A photon-timed spin challenge on the detected branch of the Sr-ion experiment."""
import argparse
from fractions import Fraction as F
import hashlib
import json
from math import pi, sin
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RESULT = HERE / "independent_results.json"
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1., -1.])
PAULI = (I, X, Y, Z)


def z_rotation(delta):
    return np.diag(np.exp(-1j * delta * np.array([1., -1.])))


def x_axis(phase):
    return np.array([[0, np.exp(-1j*phase)], [np.exp(1j*phase), 0]])


def identity_overlap(kraus):
    # Subnormalized for an accepted instrument outcome.
    return sum(abs(np.trace(k))**2 for k in kraus)/4


def six_axis_observables(kraus):
    p, passed = 0., 0.
    for op in (X, Y, Z):
        for sign in (-1, 1):
            rho = (I + sign*op)/2
            out = sum(k @ rho @ k.conj().T for k in kraus)
            p += np.trace(out).real/6
            passed += np.trace(rho @ out).real/6
    assert np.isclose((3*passed-p)/2, identity_overlap(kraus))
    return p, passed


def rotated_match(v_ops, h_ops, delta):
    correction = z_rotation(delta)
    return identity_overlap(v_ops + [correction @ k for k in h_ops])


def mixture(p, identity_weight, other):
    return [np.sqrt(p*identity_weight)*I, np.sqrt(p*(1-identity_weight))*other]


def rounded(x):
    return round(float(x), 12)


def compute():
    r = F(1, 2)
    fv, f0 = F(87, 100), F(83, 100)
    fh = (f0-r*fv)/(1-r)
    v = r*fv
    upper = 2*v + 1-r-f0
    for start, delta in ((0.13, pi/2), (1.84, pi/4), (-0.9, .31)):
        assert np.allclose(x_axis(start+delta) @ x_axis(start), z_rotation(delta))
    v_ops = mixture(float(r), float(fv), X)
    blind = []
    for error_axis in (X, Z):
        h_ops = mixture(float(1-r), float(fh), error_axis)
        values = [rotated_match(v_ops, h_ops, d*pi/4) for d in range(4)]
        assert np.isclose(values[0], float(f0))
        assert np.isclose(values[0]+values[2], values[1]+values[3])
        blind.append(rounded(values[2]))
    assert blind == list(map(rounded, (v, upper)))
    # An input-dependent click filter and coherent error also obey both linear identities.
    asymmetric = [np.diag([.52, .18]) @ z_rotation(.63), .16*Y]
    six_axis_observables(asymmetric)
    diag = [rotated_match(v_ops, asymmetric, d*pi/4) for d in range(4)]
    assert np.isclose(diag[0]+diag[2], diag[1]+diag[3])
    for op in PAULI:
        six_axis_observables([op])
    # Deterministic proposed calibration ranges. The paper gives no such joint bars.
    r_lo, r_hi = .48, .52
    fv_lo, fv_hi, f_lo = .85, .89, .81
    omega = 2*pi*3.5e6
    delta_err = omega*4e-9
    changed = [(1-rv)*(1+sin(delta_err))+2*rv*fv_hi-f_lo
               for rv in (r_lo, r_hi)]
    click = F(25, 10000)
    return {
        "printed_same_basis": {"V_identity_process_overlap": float(fv),
                               "VH_corrected_identity_process_overlap": float(f0),
                               "one_photon_uncorrected_overlap": .50,
                               "rotated_basis_separate_corrected_overlap": .85,
                               "total_photon_detection_efficiency": float(click),
                               "zeeman_frequency_hz": 3500000},
        "equal_click_weights_central_test": {
            "H_identity_overlap_inferred": rounded(fh),
            "quarter_period_ns": rounded(1e9/(4*3.5e6)),
            "quarter_period_identity_overlap_including_V_sharp": blind,
            "minimum_drop": rounded(f0-upper),
            "strict_drop_if_V_fraction_below": rounded((2*f0-1)/(2*fv-1)),
            "six_axis_same_state_rates_at_sharp_ends": [rounded((1+2*f)/3) for f in blind]},
        "proposed_error_budget_not_published": {
            "V_weight_range": [r_lo, r_hi], "V_overlap_range": [fv_lo, fv_hi],
            "original_corrected_range": [f_lo, .85], "max_extra_timing_error_ns": 4,
            "quarter_period_overlap_interval": [rounded(r_lo*fv_lo), rounded(max(changed))],
            "minimum_drop": rounded(f_lo-max(changed))},
        "one_true_eligible_scatter_all_photons_if_efficiency_transfers": {
            "unknown_miss_channel_full_interval": [rounded(click*f0), rounded(click*f0+1-click)]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = json.dumps(compute(), indent=2) + "\n"
    if args.check:
        if RESULT.read_text(encoding="utf-8") != payload:
            raise SystemExit("2233 independent numerical mismatch")
    else:
        RESULT.write_bytes(payload.encode("utf-8"))
    print("2233 independent", hashlib.sha256(payload.encode()).hexdigest()[:12])
