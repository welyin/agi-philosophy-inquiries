"""Three loaded exchange bonds, switch work, local current, and differential force."""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def permute(a, b):
    basis = np.arange(16).reshape((2,)*4)
    return np.eye(16)[basis.swapaxes(a, b).flatten()]


def spectral(h):
    ev, vec = np.linalg.eigh(h)
    spectra = {}
    for level in sorted(set(np.round(ev, 10))):
        sub = vec[:, np.isclose(ev, level, atol=2e-11)]
        spectra[float(level)] = sub @ sub.conj().T
    return spectra


def work_distribution(before, after, state):
    probabilities = {}
    for e, p in spectral(before).items():
        for f, q in spectral(after).items():
            weight = np.trace(q @ p @ state @ p).real
            if weight > 1e-12:
                key = str(round(f-e, 8))
                probabilities[key] = probabilities.get(key, 0.0)+weight
    return probabilities


def calculate(config):
    # A,W,B and the untouched reference R. Energies are measured in units of J.
    eye = np.eye(16)
    swap_wb = permute(1, 2)
    aw, ab = [(2*permute(0, i)-eye)/4 for i in (1, 2)]
    singlet_aw, singlet_br = (eye-permute(0, 1))/2, (eye-permute(2, 3))/2
    boltz = config["initial_exp_beta_J"]
    p = boltz/(boltz+3)
    d = p - 0.25
    initial = (p*singlet_aw + (1-p)*(eye-singlet_aw)/3) @ singlet_br
    g = config["drive_g_over_J"]
    spring = config["mechanics"]["lambda"]
    h0 = aw + ab
    h = h0 - g*swap_wb
    omega = 1 + 2*g
    current = 1j*(h@aw-aw@h)
    current_bare = 1j*(ab@aw-aw@ab)
    np.testing.assert_allclose(current, omega * current_bare, atol=1e-12)
    np.testing.assert_allclose(h0@swap_wb, swap_wb@h0, atol=1e-12)
    eigen = spectral(h)
    def propagator(t):
        return sum(np.exp(-1j*t*e)*v for e, v in eigen.items())

    def read(t, observable):
        u = propagator(t)
        return float(np.trace(u @ initial @ u.conj().T @ observable).real)

    contract = config["contract"]
    d0 = contract["preparation_trace_distance"]
    residual = contract["loaded_h_norm_error_in_J"]
    dt = contract["clock_halfwidth_in_hbar_over_J"]
    f_error = contract["force_operator_error_in_J"]
    h_max = np.linalg.norm(h, 2)
    f_max = 1.5*spring
    time_pars = config["clock"]
    t0 = math.pi * time_pars["early_multiple_pi"]
    t1 = math.pi * time_pars["recurrence_multiple_pi"]
    half = math.pi * time_pars["current_window_halfwidth_multiple_pi"]
    windows = {}
    for label, t in (("early", t0), ("full_recurrence", t1)):
        e_aw = read(t, aw)
        e_ab = read(t, ab)
        j_in = read(t, current)
        expected_current = d*omega*math.sin(omega*t)/2
        flow = read(t+half, aw)-read(t-half, aw)
        # Finite window here means the pulse remains on through its right end.
        np.testing.assert_allclose([e_aw, e_ab, j_in, flow],
                                   [-d*(1+math.cos(omega*t))/2, -d*(1-math.cos(omega*t))/2,
                                    expected_current, d*math.sin(omega*t)*math.sin(omega*half)], atol=2e-12)
        nodes, weights = np.polynomial.legendre.leggauss(32)
        diff_impulse = sum(weight*read((node+1)*t/2, -spring*(aw-ab))
                           for node, weight in zip(nodes, weights))*t/2
        np.testing.assert_allclose(diff_impulse, spring*d*math.sin(omega*t)/omega, atol=3e-12)
        e_hw = (d0 + residual*(t+half+dt) + h_max*dt +
                contract["single_bond_readout_halfwidth_in_J"])
        i_hw = ((t+dt)*f_error + 2*f_max*(d0*t+residual*t*t/2)
                + f_max*dt + contract["integrated_pointer_halfwidth_in_hbar"])
        windows[label] = {
            "time": t, "E_AW": e_aw, "E_AB": e_ab, "instantaneous_flow_into_AW": j_in,
            "bare_bond_part_of_flow": read(t, current_bare), "WB_contact_part_of_flow": j_in-read(t, current_bare),
            "E_AW_gain_over_symmetric_window_drive_on": flow, "differential_strain_force": read(t, -spring*(aw-ab)),
            "differential_strain_impulse_since_start": diff_impulse, "common_strain_force": read(t, -spring*h0),
            "common_strain_impulse_since_start": t*read(t, -spring*h0),
            "finite_window_gain_halfwidth": 2*e_hw, "differential_impulse_halfwidth": i_hw}
    u_end = propagator(t1)
    half_gate = math.cos(g*t1)*eye+1j*math.sin(g*t1)*swap_wb
    np.testing.assert_allclose(u_end, half_gate, atol=2e-14)
    switch = work_distribution(aw, h0, initial)
    control = work_distribution(h0, h, initial)
    mean = sum(float(e)*weight for e, weight in switch.items())
    var = sum((float(e)-mean)**2*weight for e, weight in switch.items())
    np.testing.assert_allclose([mean, var, sum(control.values())], [0, 3/16, 1], atol=1e-12)
    assert windows["early"]["differential_strain_impulse_since_start"] < -windows["early"]["differential_impulse_halfwidth"]
    assert windows["full_recurrence"]["differential_strain_impulse_since_start"] > windows["full_recurrence"]["differential_impulse_halfwidth"]
    return {"source_singlet_rate": p, "H0_spin_energies_and_multiplicities":
            {str(e if e else 0.0): int(round(np.trace(v).real/2)) for e, v in spectral(h0).items()},
            "bare_sum_energy_all_times": -d, "windows": windows,
            "boundary_work": {"close_AB_TPM": switch,"close_AB_mean": mean,"close_AB_variance": var,
                              "turn_on_control_TPM": control, "turn_on_control_mean": -g/2,
                              "turn_off_control_mean": g/2, "optional_remove_AB_at_end_mean": -read(t1, ab)},
            "at_full_recurrence_BR_singlet_probability": read(t1, singlet_br)}


def tidy(obj):
    if isinstance(obj, dict):
        return {key: tidy(v) for key, v in obj.items()}
    return round(float(obj), 11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = tidy(calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    path = HERE/"results.json"
    if args.write:
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    else:
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise SystemExit("3003: stored results differ")
        subprocess.run([sys.executable, "-B", str(HERE/"tidal_window.py"), "--check"], check=True)
        print("3003: simultaneous bond energies, current, switch work, reference and strain verified")
