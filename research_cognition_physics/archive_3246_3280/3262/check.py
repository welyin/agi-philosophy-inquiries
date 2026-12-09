"""Photon/partner coherence and strain from a single strain-dependent hopping per branch."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def branch_setup(size, coupling, gap, omega=1.):
    b = np.diag(np.sqrt(np.arange(1, size, dtype=float)), 1)
    q = b + b.T
    momentum = 1j * (b.T - b)
    number = b.T @ b
    identity = np.eye(size)
    energy, basis = np.linalg.eigh(omega * number + coupling * q)
    return {"energy": energy, "basis": basis, "q": q, "p": momentum,
            "n": number, "emission": identity + coupling * q / gap}


def amplitudes(branch, time, density_weights):
    vectors = branch["basis"]
    propagator = (vectors * np.exp(-1j * branch["energy"] * time)) @ vectors.T
    initial = propagator * np.sqrt(density_weights)
    detected = branch["emission"] @ initial
    norm = np.vdot(detected, detected).real
    def expectation(operator, state):
        return np.vdot(state, operator @ state).real
    return detected, norm, [expectation(branch["q"], initial),
                            expectation(branch["p"], initial),
                            expectation(branch["n"], initial),
                            expectation(branch["n"], detected) / norm]


def simulate(size, g, gap, thermal, width):
    n = np.arange(size)
    ratio = thermal / (1 + thermal)
    probs = ratio**n * (1 - ratio) / (1 - ratio**size)
    first = branch_setup(size, g, gap)
    second = branch_setup(size, -g, gap)
    nodes, weights = np.polynomial.legendre.leggauss(12)
    out = {}
    for name, time in (("quarter", np.pi/2), ("half", np.pi), ("full", 2*np.pi)):
        h, norm_h, mechanics = amplitudes(first, time, probs)
        v, norm_v, other = amplitudes(second, time, probs)
        np.testing.assert_allclose([norm_h, *mechanics], [norm_v, -other[0], -other[1],
                                   other[2], other[3]], rtol=2e-10, atol=3e-11)
        alpha = g * (np.exp(-1j*time) - 1)
        np.testing.assert_allclose(mechanics[:3], [2*alpha.real, 2*alpha.imag,
                                   thermal + abs(alpha)**2], atol=5e-11)
        assert abs(mechanics[2] + g*mechanics[0] - thermal) < 5e-11
        condon = np.exp(-2 * (2*thermal + 1) * abs(alpha)**2)
        overlap = np.vdot(v, h) / norm_h
        integrated_cross = 0j
        integrated_count = 0.
        for node, weight in zip(nodes, weights):
            delay = time + width * node / 2
            wave_h, power, _ = amplitudes(first, delay, probs)
            wave_v, _, _ = amplitudes(second, delay, probs)
            integrated_count += weight * power / 2
            integrated_cross += weight * np.vdot(wave_v, wave_h) / 2
        gated = abs(integrated_cross) / integrated_count
        out[name] = [norm_h, *mechanics, condon, abs(overlap), gated, (1+gated)/2]
    # Displaced ground state of a relaxed excited branch, an independent preparation.
    alpha = -g
    measured = first["emission"] @ first["basis"][:, 0]
    strengths = abs(measured[:6])**2
    expected = np.array([np.exp(-alpha**2) * alpha**(2*i)/math.factorial(i)
                         * (1 + g/gap*(alpha + i/alpha))**2 for i in range(6)])
    np.testing.assert_allclose(strengths, expected, rtol=2e-10, atol=2e-12)
    out["stationary_one_to_zero_sideband_ratio"] = strengths[1] / strengths[0]
    out["stationary_zero_and_first_photon_energy"] = [gap - g*g, gap-g*g-1]
    echo = (1 - (2*thermal+1)*(g/gap)**2)/(1 + (2*thermal+1)*(g/gap)**2)
    assert abs(out["full"][6] - echo) < 2e-11
    return out


def compare(left, right):
    assert left.keys() == right.keys()
    for key in left:
        if isinstance(left[key], dict):
            compare(left[key], right[key])
        else:
            np.testing.assert_allclose(left[key], right[key], atol=8e-10, rtol=1e-9)


def calculation():
    s = json.loads((HERE / "inputs.json").read_bytes())
    plus_minus = np.array(s["gaps_at_plus_and_minus_Q"])
    g1, g2 = (plus_minus[:,0] - plus_minus[:,1])/(2*s["static_Q"])
    assert abs(g1 + g2) < 1e-12
    gap = s["gap_at_zero"]
    args = (g1, gap, s["thermal_mean_n"], s["relative_gate_width"])
    low, high = [simulate(size, *args) for size in s["fock_sizes"]]
    compare(low, high)
    fields = ("relative_port_power", "mean_Q", "mean_P", "mean_n_before",
              "mean_n_given_photon", "constant_current_visibility", "instant_visibility",
              "gated_visibility", "gated_phase_corrected_Bell_fidelity")
    for instant in ("quarter", "half", "full"):
        high[instant] = dict(zip(fields, high[instant]))
    return high


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    value = calculation()
    path = HERE / "results.json"
    if p.parse_args().check:
        compare(value, json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")
    print("3262: strain, conditional photon visibility and relaxed-source sidebands verified")
