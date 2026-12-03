"""Independent-calibration predictions for a dispersively coupled passive network."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
RESULT = HERE / "results.json"
PAPER = CFG["published_main_device"]
RATE = 2*math.pi/1000  # angular frequency per ns per cyclic MHz


def rnd(value):
    return round(float(value), 10) + 0.


def pair(z):
    return [rnd(z.real), rnd(z.imag)]


def branch(chi, hop, kc, kb, T):
    # Common input is one main-cavity photon. Each damping record is a distinct line.
    effective = np.array([[-.5j*kc, hop], [hop, chi-.5j*kb]], complex)
    lam, vectors = np.linalg.eig(-1j*effective)
    coeff = vectors * np.linalg.solve(vectors, [1, 0])
    return coeff @ np.exp(lam*T), lam, coeff


def inner_integral(left, right, row, T):
    _, eig_l, coef_l = left
    _, eig_r, coef_r = right
    powers = eig_l.conj()[:, None] + eig_r[None, :]
    integral = np.expm1(powers*T)/powers
    return coef_l[row].conj() @ integral @ coef_r[row]


def buffer_holdout():
    example = CFG["illustrative_two_mode_device_not_fit_to_experiment"]
    chi = RATE*PAPER["bare_buffer_chi0_over_2pi_MHz"]
    kc = RATE*example["main_bare_loss_over_2pi_MHz"]
    kb = RATE*example["buffer_bare_loss_over_2pi_MHz"]
    hop = RATE*example["coherent_hop_over_2pi_MHz"]
    T = example["window_ns"]
    g = branch(chi/2, hop, kc, kb, T)
    e = branch(-chi/2, hop, kc, kb, T)
    dwell = inner_integral(e, g, 1, T)
    residual = np.vdot(e[0], g[0])
    main_leak = kc*inner_integral(e, g, 0, T)
    buffer_leak = kb*dwell
    full = residual+main_leak+buffer_leak
    assert np.allclose(1-1j*chi*dwell, full)
    exposures = []
    for arm in (g, e):
        times = [inner_integral(arm, arm, k, T).real for k in (0, 1)]
        assert np.isclose(np.vdot(arm[0], arm[0]).real + np.dot([kc, kb], times), 1.)
        exposures.append(times[1])
    # Numerical waveform samples check the continuous matched integral independently.
    ts = np.linspace(0, T, 10001)
    fields = [(arm[2] @ np.exp(arm[1][:, None]*ts))[1] for arm in (g, e)]
    sampled = fields[1].conj()*fields[0]
    integral_grid = np.sum((sampled[:-1]+sampled[1:])/2) * (ts[1]-ts[0])
    assert abs(integral_grid-dwell)<1e-7
    # Real conditional pi shift on the departing buffer photon, before the Ramsey read.
    competitor = residual + main_leak-buffer_leak
    err_b = example["target_buffer_field_absolute_error_each_branch"]
    err_chi = example["bare_chi_relative_error"]
    budget = chi*((1+err_chi)*T*(2*err_b+err_b**2)+err_chi*abs(dwell))
    n = PAPER["coherent_initial_mean_approx"]
    return {"local_overlap_integral_ns": pair(dwell),
            "buffer_dwell_g_e_ns": [rnd(t) for t in exposures],
            "residual_main_and_buffer": pair(residual),
            "integrated_output_main_buffer": [pair(main_leak), pair(buffer_leak)],
            "one_photon_Ramsey": pair(full),
            "coherent_probe_Ramsey_at_mean_three": pair(cmath.exp(n*(full-1))),
            "conditional_phase_on_emission_competitor": pair(competitor),
            "one_photon_distance_between_candidates": rnd(abs(full-competitor)),
            "calibration_absolute_error_bound": rnd(budget)}


def sqrt_positive(m):
    w, v = np.linalg.eigh(m)
    assert min(w) > -1e-12
    return (v*np.sqrt(np.maximum(w, 0))) @ v.conj().T


def waveform_holdout():
    cfg = CFG["two_waveform_passive_network_design"]
    loss = cfg["bright_loss_probability"]
    t = math.sqrt(1-loss)
    plus, minus = np.array([[1., 1.], [1., -1.]])/math.sqrt(2)
    p, q = np.outer(plus,plus), np.outer(minus,minus)
    g, e = t*p+q, p-1j*t*q
    ident = np.eye(2)
    lg, le = ident-g.conj().T@g, ident-e.conj().T@e
    visible = e.conj().T @ g
    assert np.allclose(lg, loss*p) and np.allclose(le, loss*q)
    assert np.isclose(np.trace(sqrt_positive(lg)@sqrt_positive(le)), 0, atol=1e-7)
    pred = []
    for c in (1., 1j, -1.):
        # Each is a single-particle isometry into two accessible and one shared hidden output.
        sg = np.vstack((g, c*math.sqrt(loss)*plus))
        se = np.vstack((e, math.sqrt(loss)*minus))
        assert np.allclose(sg.conj().T@sg, ident) and np.allclose(se.conj().T@se, ident)
        total = se.conj().T @ sg
        assert np.allclose(np.trace(total), np.trace(visible))
        assert np.isclose(plus @ total @ plus, t)
        assert np.isclose(minus @ total @ minus, 1j*t)
        pred.append([pair(z) for z in np.diag(total)])
    # Equal incoherent selection of the orthogonal lab waveforms is a one-photon state.
    base = np.trace(visible)/2
    slack = (math.sqrt(loss*cfg["nominal_dark_loss_upper"])
             +cfg["visible_mean_complex_overlap_error"])
    return {"each_lab_input_each_branch_missing": rnd(lg[0, 0]),
            "mean_overlab_predicted_complex_Ramsey": pair(base),
            "separate_output_examples_1_i_minus1": pred,
            "matched_plus_minus_Ramsey": [pair(t), pair(1j*t)],
            "robust_mean_complex_error": rnd(slack),
            "robust_mean_phase_error_rad": rnd(math.asin(slack/abs(base)))}


def run():
    bounds = PAPER["main_cavity_linewidth_over_2pi_MHz_range"]
    windows = [PAPER["calibration_window_ns"], PAPER["parameter_window_ns"]]
    return {"Wang_table1_single_exponential_cavity_population_fraction": {
                str(T): [rnd(math.exp(-RATE*b*T)) for b in reversed(bounds)] for T in windows},
            "new_two_mode_design": buffer_holdout(),
            "new_two_input_loss_port_design": waveform_holdout()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    payload = json.dumps(run(), indent=2) + "\n"
    if args.check:
        if RESULT.read_text(encoding="utf-8") != payload:
            raise SystemExit("2235 result mismatch")
    else:
        RESULT.write_bytes(payload.encode())
    print("2235 checked", hashlib.sha256(payload.encode()).hexdigest()[:12])
