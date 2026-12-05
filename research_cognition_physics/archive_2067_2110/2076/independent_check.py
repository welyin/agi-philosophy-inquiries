"""Verify actual four-basis selection, rotor entanglement and conversion to material counts."""
import argparse
import hashlib
import json
from fractions import Fraction
from math import ceil, sqrt
from pathlib import Path

import numpy as np


def proj(v):
    return np.outer(v, v.conj())


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)


def frac(n):
    return str(Fraction(float(np.real(n))).limit_denominator(10000000))


def click_matrix():
    omega = np.exp(2j*np.pi/3)
    x = np.arange(3)
    fourier = omega**np.outer(x, x)/sqrt(3)
    bases = [np.eye(3)] + [np.diag(omega**(a*x*x))@fourier for a in range(3)]
    effect = np.zeros((9, 9), complex)
    for basis in bases:
        for k in range(3):
            v = basis[:, k]
            effect += proj(np.kron(v, v.conj()))/4
    check(effect, (np.eye(9) + 3*proj(np.eye(3).reshape(-1)/sqrt(3)))/4)
    return effect


def traceless_basis():
    basis = []
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        unit = np.zeros((3, 3), complex)
        unit[i, j] = 1
        basis += [sqrt(1.5)*(unit+unit.T), sqrt(1.5)*(unit-unit.T)/1j]
    basis += [sqrt(1.5)*np.diag([1, -1, 0]), np.diag([1, 1, -2])/sqrt(2)]
    check(sum(f@f for f in basis), 8*np.eye(3))
    return basis


def calculate():
    click = click_matrix()
    basis = traceless_basis()
    bell = np.eye(3).reshape(-1)/sqrt(3)
    # One adjoint index per rotor: order is first a, then c in F_c F_a.
    wave = np.array([(c@a).reshape(-1)/(8*sqrt(3)) for a in basis for c in basis])
    check(np.vdot(wave, wave), 1)
    target = np.eye(8).reshape(-1)/sqrt(8)
    check(target.conj()@wave, bell/sqrt(8))
    post = wave@click.T@wave.conj().T
    success = np.trace(post).real
    density = post/success
    fid = np.vdot(target, density@target).real
    check([success, fid], [11/32, 4/11])
    check(np.trace(density.reshape(8, 8, 8, 8), axis1=0, axis2=2), np.eye(8)/8)
    check(np.trace(density.reshape(8, 8, 8, 8), axis1=1, axis2=3), np.eye(8)/8)
    # Cross-pair assignment connects every material qutrit to its dual; no physical carrier exchange.
    mapping = np.array([f.reshape(-1)/sqrt(3) for f in basis]).T
    check(mapping.conj().T@mapping, np.eye(8))
    swap = np.eye(9).reshape(3, 3, 3, 3).transpose(0, 1, 3, 2).reshape(9, 9)
    cross = (mapping.conj().T@(swap/3)@mapping.conj()).reshape(-1)
    check(cross, sqrt(8/9)*target)
    physical_fidelity = np.vdot(cross, density@cross).real**2
    check(physical_fidelity, 1024/9801)
    return {
        "single_sharp_return": frac(np.linalg.norm(wave@bell)**2),
        "single_finite_reader_click": frac(success),
        "two_true_sharp_returns_per_ready_input": "1/64",
        "two_finite_clicks_per_ready_input": frac(success**2),
        "singlet_character_fidelity_given_two_finite_clicks": frac(fid**2),
        "rotor_Schmidt_number_lower_bound": ceil(64*fid**2),
        "two_local_kinetic_ground_flags_given_prepared_meter_inputs": "1/4096",
        "mean_four_finite_signed_scores_on_conditional_branch": frac(physical_fidelity),
        "separable_upper_bound_score": "1/81",
        "one_rotor_independent_complete_twirl_score": "1/5184",
        "six_independent_root_eligibility": str(Fraction(3, 8)**6),
        "through_four_external_settings_per_six_ready_roots_ideal_transport":
            str(Fraction(3, 8)**6 * Fraction(121, 1024) / 4096),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    raw = (json.dumps(calculate(), indent=2)+"\n").encode("utf-8")
    output = Path(__file__).with_name("independent_results.json")
    if args.check:
        if output.read_bytes() != raw:
            raise SystemExit("rotor coincidence certificate differs")
    else:
        output.write_bytes(raw)
    print("2076 conditional transfer to four physical settings", hashlib.sha256(raw).hexdigest()[:12])
