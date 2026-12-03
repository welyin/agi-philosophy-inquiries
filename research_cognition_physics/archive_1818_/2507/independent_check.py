"""Finite-time six-ticket circuit completion versus rotor energy TPM."""

import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def finite_gate(n, sign, a, q, g, duration, work_gap):
    e0 = a * n**2
    e1 = a * (n + sign * q) ** 2 - work_gap
    energies, vecs = np.linalg.eigh([[e0, g], [g, e1]])
    unitary = (vecs * np.exp(-1j * energies * duration)) @ vecs.conj().T
    detuning = e1 - e0
    omega = math.hypot(g, detuning / 2)
    analytic = -1j * cmath.exp(-1j * (e0 + e1) * duration / 2)
    analytic *= g * math.sin(omega * duration) / omega
    assert abs(analytic - unitary[1, 0]) < 3e-12
    assert abs(sum(abs(unitary[:, 0]) ** 2) - 1) < 3e-12
    return analytic


def rounded(x):
    return round(float(x), 12)


def calculate():
    a, q = 1 / 36, 6
    e = a * q**2
    g, duration = 1 / (2 * math.sqrt(3)), math.pi * math.sqrt(3) / 2
    arms = {}
    for sign in (-1, 1):
        amp = finite_gate(0, sign, a, q, g, duration, 0)
        p = abs(amp) ** 2
        ws, ps = np.array([0.0, e]), np.array([1 - p, p])
        mean = float(ps @ ws)
        var = float(ps @ (ws - mean) ** 2)
        m3 = float(ps @ (ws - mean) ** 3)
        assert abs(m3 - 3 / 32) < 1e-12
        arms[str(sign)] = dict(done=rounded(p), actual_mean=rounded(mean),
                               variance=rounded(var), third_central=rounded(m3),
                               third_conditional_on_done=0)
    half_width, high_g, eps = 6, 10.1, 0.01
    tau = math.pi / (2 * high_g)
    ns = np.arange(-half_width, half_width + 1)
    amps = np.array([finite_gate(int(n), 1, a, q, high_g, tau, e) for n in ns])
    x = a * q * half_width / high_g
    worst_success = float(min(abs(amps) ** 2))
    lower = 1 - x**2 - math.pi**2 / 16 * x**4
    assert lower <= worst_success and lower >= 1 - eps
    # Pointwise compensated and filtered, tested on a maximally entangled input.
    filt = math.sqrt(worst_success) / amps
    assert max(abs(filt)) <= 1 + 1e-12
    received_chosen = filt * amps
    flag_p = float(np.mean(abs(received_chosen) ** 2))
    returned_f = float(abs(np.mean(received_chosen)) ** 2 / flag_p)
    assert abs(returned_f - 1) < 1e-12
    # Projectors on the same energy sectors at input & output only apply to V=0.
    ratios = []
    for n in (100, 1000, 10000):
        detuning = 2 * a * n * q
        ratios.append(rounded(4 * high_g**2 / (4 * high_g**2 + detuning**2)))
    return dict(units="hbar=1, A=1/36, q=6, rotor gap E=A*q^2=1",
                same_electric_only_source_both_directions=arms,
                finite_flux_band=dict(half_width=half_width, target_failure=eps,
                    necessary_square_pulse_g=rounded(a*q*half_width*math.sqrt((1-eps)/eps)),
                    selected_g=high_g, pulse_time=rounded(tau),
                    guaranteed_population=rounded(lower), true_uniform_filter_rate=rounded(flag_p),
                    conditional_entanglement_fidelity=rounded(returned_f),
                    widely_separated_flux_100_1000_10000_maximum_populations=ratios))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    contents = json.dumps(calculate(), ensure_ascii=False, indent=2) + "\n"
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert target.read_text(encoding="utf-8") == contents
    else:
        target.write_text(contents, encoding="utf-8")
    print(hashlib.sha256(contents.encode()).hexdigest()[:12])
