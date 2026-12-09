"""Read the signed angular momentum exchange and the surviving partner from phase scans."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def unitary(hamiltonian, duration):
    values, basis = np.linalg.eigh(hamiltonian)
    return (basis * np.exp(-1j * duration * values)) @ basis.conj().T


def operators(cfg):
    spin = cfg["spin"]
    j = np.arange(-spin, spin + 1)
    pair = np.diag((spin * (spin + 1) - j[:-1] * (j[:-1] + 1)) / (spin * (spin + 1)), k=-1)
    step = np.array([[0, 0], [1, 0]])
    z = np.diag([1., -1.])
    kin = cfg["pair_quadratic_coefficient"] * np.kron(np.eye(2), np.diag(j**2))
    base = kin + cfg["site_detuning"] * np.kron(z, np.eye(len(j)))
    base += cfg["direct_exchange"] * np.kron(step + step.T, np.eye(len(j)))
    assisted = cfg["paired_exchange"] * np.kron(step, pair)
    return j, base, assisted, kin


def channels(angle, cfg, j, base, assisted):
    link = np.exp(1j * angle) * assisted
    u = unitary(base + link + link.conj().T, cfg["interaction_time"])
    blocks = u.reshape(2, len(j), 2, len(j))[:, :, :, cfg["spin"]].transpose(1, 0, 2)
    return u, blocks


def run(cfg):
    j, base, assisted, kin = operators(cfg)
    u, blocks = channels(0, cfg, j, base, assisted)
    d = len(j)
    bell = np.eye(2).ravel() / math.sqrt(2)
    vectors = np.array([np.kron(k, np.eye(2)) @ bell for k in blocks])
    joint = np.array([np.outer(v, v.conj()) for v in vectors])
    probabilities = joint.trace(axis1=1, axis2=2).real
    assert abs(sum(probabilities) - 1) < 1e-12
    # Compute the interference arms from separate Hamiltonians, without inserting the identity under test.
    def fringe(angle):
        _, shifted = channels(angle, cfg, j, base, assisted)
        v_shift = np.array([np.kron(k, np.eye(2)) @ bell for k in shifted])
        return sum(np.outer(v, w.conj()) for v, w in zip(v_shift, vectors))

    angles = 2 * math.pi * np.arange(d) / d
    frames = np.array([fringe(a) for a in angles])
    reconstructed = np.einsum("ja,amn->jmn", np.exp(-1j * np.outer(j, angles)), frames) / d
    assert np.allclose(reconstructed, joint)
    hold = cfg["held_out_angle"]
    assert np.allclose(np.einsum("j,jmn->mn", np.exp(1j * j * hold), reconstructed), fringe(hold))
    # The off-diagonal total energy closes on the finite, initially stationary pair of rotors.
    h = base + assisted + assisted.conj().T
    rho0 = np.kron(np.eye(2) / 2, np.diag((j == 0).astype(float)))
    rho = u @ rho0 @ u.conj().T
    total_change = np.trace((rho - rho0) @ h).real
    quadratic = np.dot(probabilities, cfg["pair_quadratic_coefficient"] * j**2)
    assert abs(total_change) < 1e-11 and abs(quadratic - np.trace(rho @ kin).real) < 1e-12
    swap = np.array([[0, 1], [1, 0]])
    outcome_bell = np.kron(swap, np.eye(2)) @ bell
    conditional = np.einsum("i,jik,k->j", outcome_bell, joint, outcome_bell).real
    def rounded(x):
        return [round(float(t), 11) for t in x]
    chi = np.trace(fringe(hold))
    return {
        "rotor_quantum_numbers": [int(x) for x in j], "direct_probabilities": rounded(probabilities),
        "mean_kick_hbar": round(float(probabilities @ j), 11),
        "mean_square_kick_hbar2": float(probabilities @ j**2),
        "quadratic_energy_total": float(quadratic), "source_share_of_quadratic_energy": float(quadratic * cfg["source_fraction_quadratic"]),
        "site_and_exchange_energy_change": float(np.trace((rho - rho0) @ (h - kin)).real),
        "flipped_bell_joint_probabilities": rounded(conditional),
        "flipped_bell_given_recoil": rounded(conditional / probabilities),
        "independent_angle_fringe_real_imag": rounded([chi.real, chi.imag]),
        "error_per_recoil_probability_if_each_trace_fringe_bounded": cfg["fringe_error_design"],
    }


def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
