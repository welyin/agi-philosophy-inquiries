"""Clamped gauge oscillators, a coherent route and the corrected thermal ledger."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


P = read("inputs.json")
D = read(P["device"])
OLD = read(P["frequencies_for_calibration"])
H, KB = D["Planck_Js"], D["Boltzmann_J_per_K"]
F0, ELL, LAM = D["f0_Hz"], D["length_unit_m"], D["lambda"]


def fit_from_two_lines(lines):
    delta = D["symmetric_displacement_m"] / ELL
    width = D["frequency_halfwidth_Hz"]
    intervals = []
    for v, (fm, fp) in zip((1, 3), lines):
        denom = 8 * delta * F0**2 * LAM * v**2
        intervals.append([((fp+s*width)**2-(fm-s*width)**2)/denom for s in (-1, 1)])
    return intervals


def circuit_checks():
    signs = []
    sites = np.array(list(itertools.product(range(6), repeat=3)))
    for m in P["modes"].values():
        polarization = np.array([float(n == 0) for n in m])
        phase = (-1.)**(sites @ (np.array(m)//3))
        signs.append((phase[:, None]*polarization/math.sqrt(216)).ravel())
        d = np.where(np.array(m) == 3, -2., 0.)
        curl = np.cross(d, np.eye(3)).T
        v = d*d
        for x, alpha, beta in itertools.product((-.01, 0., .01), (1,), (0, 1)):
            r = alpha+beta*(v-1)
            k = curl.T @ np.diag(1+LAM*v*(1+x*r)**2) @ curl
            expected = 8*(1+4*LAM*(1+x*(alpha+3*beta))**2)
            np.testing.assert_allclose(k @ polarization, expected*polarization, atol=1e-12)
    np.testing.assert_allclose(np.array(signs) @ np.array(signs).T, np.eye(3), atol=1e-12)


def pulse_output(p, eta):
    # Single-excitation order R, A, B. The opposite exchange phase is pi.
    separation = np.array([0., 1., -1.])
    generator = np.outer(separation, separation)
    eps, vec = np.linalg.eigh(generator)
    swap = (vec*np.exp(-.5j*np.pi*eps)) @ vec.conj().T
    np.testing.assert_allclose(swap, np.eye(3)[[0, 2, 1]], atol=1e-15)
    bell = swap @ (np.array([1., 1., 0.])/math.sqrt(2))
    # Carry the loss flag through to the readout. No success conditioning.
    pair = np.zeros((4, 4), complex)  # 00, 01, 10, 11
    pair[0, 0] = 1-p
    rb = np.array([bell[2], bell[0]])
    pair[1:3, 1:3] = p*np.outer(rb, rb.conj())
    pair[1, 2] *= eta
    pair[2, 1] *= eta
    assert np.min(np.linalg.eigvalsh(pair)) >= -1e-12
    transposed = pair.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
    return {"unconditional_visibility": float(2*pair[1, 2].real),
            "p_00_01_10_11": np.diag(pair).real.tolist(),
            "minimum_partial_transpose_eigenvalue": float(np.linalg.eigvalsh(transposed)[0])}


def spectator_shells():
    weights = np.zeros(3)
    heat = 0.
    spectators = 0
    address = list(P["modes"].values())
    cold, hot = D["temperatures_K"]
    for m in itertools.product(range(6), repeat=3):
        if m == (0, 0, 0):
            continue
        d = 2*np.sin(np.pi*np.array(m)/6)
        v = np.rint(d*d).astype(int)
        curl = np.cross(d, np.eye(3)).T
        eig, vec = np.linalg.eigh(curl.T @ np.diag(1+LAM*v) @ curl)
        for index in (1, 2):
            u = vec[:, index]
            if list(m) in address and abs(u[m.index(0)]) > .99:
                continue
            spectators += 1
            f = F0*math.sqrt(eig[index])
            dn = 1/math.expm1(H*f/(KB*hot))-1/math.expm1(H*f/(KB*cold))
            heat += H*f*dn
            weighted = -H*dn*F0**2/(f*ELL)*1e18*LAM*v*abs(curl @ u)**2
            weights += [sum(weighted[v == shell]) for shell in (1, 3, 4)]
    assert spectators == 427
    return weights, heat


def calculate():
    circuit_checks()
    f = F0*math.sqrt(8*(1+4*LAM))
    fprime = f*(4*LAM)/(1+4*LAM)/ELL
    nu, lifetime = P["swap_rate_Hz"], P["common_population_lifetime_s"]
    tau = .25/nu
    p = math.exp(-tau/lifetime)
    window = P["force_gate_after_swap_s"]/lifetime
    mean_p = p*(-math.expm1(-window))/window
    coherent = pulse_output(p, P["relative_phase_visibility"])
    dephased = pulse_output(p, 0.)
    np.testing.assert_allclose(coherent["p_00_01_10_11"], dephased["p_00_01_10_11"])
    floor = coherent["unconditional_visibility"]-P["visibility_read_halfwidth"]
    assert floor > 2*math.sqrt(P["final_p11_upper"])
    n = np.array([1/math.expm1(H*f/(KB*t)) for t in D["temperatures_K"]])
    entropy = 3*((n+1)*np.log1p(n)-n*np.log(n))
    buffer_energy = 3*H*f*n
    work_gate = (1-p)*H*nu/2
    emitted = (1-p)*H*(f+nu/2)
    assert abs(H*f + work_gate - emitted - p*H*f) < 1e-36
    weights, q427 = spectator_shells()
    rows = []
    for old in OLD["rows"]:
        alpha, beta, _ = old["coefficients"]
        g4 = alpha + 3*beta
        one = -H*fprime*mean_p*1e18
        line_ranges = fit_from_two_lines(old["frequencies_at_minus_plus_Hz"])
        calibrated = sorted(one*(1.5*b-.5*a) for a,b in itertools.product(*line_ranges))
        ferr = D["force_difference_halfwidth_N"]*1e18
        f430 = old["force_from_stress_aN"]
        q430 = old["hot_minus_cold_fixed_position_energy_J"]
        f427 = f430+3*H*fprime*g4*(n[1]-n[0])*1e18
        np.testing.assert_allclose(weights @ [alpha, alpha+2*beta, g4], f427, rtol=1e-12)
        np.testing.assert_allclose(q427, q430-(buffer_energy[1]-buffer_energy[0]), rtol=1e-12)
        g4_observed = sorted([g4-ferr/one, g4+ferr/one])
        thermal_bound = sorted(weights @ corner for corner in itertools.product(
            *line_ranges, g4_observed))
        rows.append({"alpha_beta": [alpha, beta],
                     "one_quantum_force_boxcar_minus_purged_blank_aN": one*g4,
                     "calibration_only_interval_aN": [calibrated[0], calibrated[-1]],
                     "read_interval_aN": [calibrated[0]-ferr, calibrated[-1]+ferr],
                     "thermal_force_hot_minus_cold_427_aN": f427,
                     "if_single_force_read_at_nominal_predict_427_aN":
                         [thermal_bound[0], thermal_bound[-1]],
                     "energy_hot_minus_cold_427_J": q430-(buffer_energy[1]-buffer_energy[0]),
                     "one_quantum_force_shift_per_gamma_aN": 3*one,
                     "thermal_427_force_shift_per_gamma_aN":
                         OLD["added_positive_square_unit_gamma_force_shift_aN"]
                         +9*H*fprime*(n[1]-n[0])*1e18})
    assert rows[1]["read_interval_aN"][1] < rows[0]["read_interval_aN"][0]
    return {"frequency_Hz": f, "swap_duration_s": tau, "survival_at_swap": p,
            "force_shell_weights_1_3_4_aN": weights.tolist(),
            "mean_window_survival": mean_p, "survival_at_window_end": p*math.exp(-window),
            "coherent": coherent, "phase_erased": dephased, "bath_occupations": n.tolist(),
            "exported_three_mode_buffer_energy_J": buffer_energy.tolist(),
            "exported_three_mode_buffer_entropy_over_kB": entropy.tolist(),
            "delivered_excitation_energy_J": H*f, "net_gate_work_J": work_gate,
            "bath_gain_during_gate_J": emitted, "rows": rows}


def verify(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            verify(actual[key], saved[key])
    elif isinstance(actual, list) and actual and isinstance(actual[0], dict):
        assert len(actual) == len(saved)
        for row, ref in zip(actual, saved):
            verify(row, ref)
    else:
        np.testing.assert_allclose(actual, saved, rtol=1e-10, atol=0.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = calculate()
    if args.check:
        verify(data, read("results.json"))
        print("3695 three rails, unconditional partner, finite-gate force and 427-mode ledger verified")
    else:
        print(json.dumps(data, indent=2, allow_nan=False))
