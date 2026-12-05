"""Test a six-word exchange trimer with a finite, rung-addressed work receiver."""
import argparse
from fractions import Fraction
import hashlib
from itertools import permutations
import json
from math import pi, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def close(left, right):
    np.testing.assert_allclose(left, right, atol=2e-12, rtol=1e-12)


def numbers(value):
    value = np.asarray(value).real.round(10)
    return np.where(np.abs(value) < 5e-11, 0.0, value).tolist()


def evolve(h, duration):
    e, v = np.linalg.eigh(h)
    return (v * np.exp(-1j * e * duration)) @ v.conj().T


def bond(i, j):
    a = np.zeros((3, 3))
    a[i, j] = 1
    return a


def calculate():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    words = list(permutations(range(3)))
    eye = np.eye(6)
    a, b = (eye[:, words.index(tuple(map(int, w)))] for w in cfg["business_words"])
    work = np.eye(3)
    positive = np.ones(6) / sqrt(6)
    eps = np.array([(-1)**sum(x > y for i, x in enumerate(w) for y in w[i+1:])
                    for w in words]) / sqrt(6)
    p, e = np.outer(positive, positive), np.outer(eps, eps)
    m = eye - p - e
    swaps = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        swap = np.zeros((6, 6))
        for k, w in enumerate(words):
            flipped = list(w)
            flipped[i], flipped[j] = w[j], w[i]
            swap[words.index(tuple(flipped)), k] = 1
        swaps.append(swap)
    h = cfg["equal_exchange"] * sum(swaps)
    close(h, 3 * (p - e))
    code = np.column_stack((a, b))
    hadamard = np.array([[1, 1], [1, -1]]) / sqrt(2)
    root = np.eye(2)
    initial = np.column_stack([np.kron(r, a) for r in root])
    control_swap = np.kron(np.diag([1, 0]), eye) + np.kron(np.diag([0, 1]), swaps[1])
    close(control_swap @ np.kron(root, h), np.kron(root, h) @ control_swap)
    for n in range(2):
        post = np.kron(hadamard[n:n+1, :], eye) @ control_swap @ initial
        close(post.conj().T @ post, root / 2)
        close(post, code @ np.diag([1, (-1)**n]) / sqrt(2))
    close(code.T @ m @ code, 2 * root / 3)
    close(hadamard @ code.T @ p @ code @ hadamard, np.diag([1/3, 0]))
    close(hadamard @ code.T @ e @ code @ hadamard, np.diag([0, 1/3]))
    u = m @ a / sqrt(2/3)
    v = m @ b / sqrt(2/3)
    close(u @ v, 0)
    address = np.diag([sum(i == x for i, x in enumerate(w)) - 1 for w in words])
    close(address @ eps, u)
    close(address @ positive, u)
    lowering = m @ address @ p + e @ address @ m
    close(lowering, np.outer(u, positive) + np.outer(eps, u))
    rest = np.kron(h, work) + np.kron(eye, np.diag(cfg["work_levels"]))
    interactions, bare_interactions = [], []
    for rung, sign in ((0, 1), (1, -1)):
        forward = np.kron(lowering, bond(rung+1, rung))
        h_int = sign * (forward + forward.T)
        close(h_int @ rest, rest @ h_int)
        interactions.append(h_int)
        bare_interactions.append(sign * np.kron(address, bond(rung+1, rung)+bond(rung, rung+1)))
    unitary = evolve(interactions[1], pi/2) @ evolve(interactions[0], pi/2)
    ground_rung = [np.kron(eps, w) for w in work]
    take = np.vstack(ground_rung)
    inputs = np.column_stack([np.kron(r, work[0]) for r in (a, b)])
    outputs = unitary @ inputs
    a_out = np.array([1/sqrt(6), -1j * sqrt(2/3), 1/sqrt(6)])
    close(take @ outputs[:, 0], a_out)
    close(take @ outputs[:, 1], [-1/sqrt(6), 0, 1/sqrt(6)])
    close(unitary.conj().T @ outputs, inputs)
    amp = (take @ outputs)[[0, 2]]
    close(amp, np.array([[1, -1], [1, 1]]) / sqrt(6))
    close(amp.conj().T @ amp, root / 3)
    outer = take[[0, 2]].T @ take[[0, 2]]
    returned = unitary.conj().T @ outer @ outputs / sqrt(1/3)
    close(inputs.T @ returned, root / sqrt(3))
    # The reference is coherent; the second tensor index is an isolated partner.
    target_bell = inputs / sqrt(2)
    assert abs(abs(np.vdot(target_bell, returned / sqrt(2)))**2 - 1/3) < 2e-12
    rooted_contributions = [
        unitary.conj().T @ np.outer(row, row) @ outputs / sqrt(2/3)
        for row in take[[0, 2]]
    ]
    close(sum(abs(np.vdot(target_bell, branch))**2 for branch in rooted_contributions), 1/6)
    all_epsilon = take @ outputs
    close(all_epsilon.conj().T @ all_epsilon, np.diag([1, 1/3]))
    ideal_bell = sqrt(3/2) * amp.flatten()
    bell_dephased = np.kron(np.eye(2), np.ones((2,2))) * np.outer(ideal_bell, ideal_bell.conj())
    close(ideal_bell.conj() @ bell_dephased @ ideal_bell, 1/2)
    weights = abs(a_out)**2
    ready = Fraction(cfg["ordered_and_parent_ready"])
    coupling = cfg["rectangular_coupling_over_J"]
    duration = pi/(2*coupling)
    finite = (evolve(rest + coupling*bare_interactions[1], duration)
              @ evolve(rest + coupling*bare_interactions[0], duration))
    finite_out = finite @ inputs
    finite_amp = (take @ finite_out)[[0, 2]]
    acceptance = finite_amp.conj().T @ finite_amp
    conditional_bell = (abs(np.trace((sqrt(3)*amp).conj().T @ finite_amp))**2 /
                        (2 * np.trace(acceptance).real))
    switch_work = finite_out.conj().T @ rest @ finite_out - inputs.T @ rest @ inputs
    return {
        "word_order": ["".join(map(str,w)) for w in words],
        "address_coupling": numbers(address.diagonal()),
        "two_middle_projection_gram": numbers(code.T @ m @ code),
        "fixed_word_work_probabilities": numbers(weights),
        "fixed_word_mean_stored_energy_J": numbers(weights @ np.array(cfg["work_levels"])),
        "fixed_word_return_fidelity_no_read_outer_vs_middle_all_rungs": numbers([1, (weights[0]+weights[2])**2+weights[1]**2, weights @ weights]),
        "conserving_loader_Xplus_success_and_sharp_bound":"1/2",
        "conditional_outer_qbit_success_and_sharp_bound":"1/3",
        "only_checking_trimer_for_word_012_and_021":numbers(np.diag(all_epsilon.conj().T @ all_epsilon)),
        "conditional_Bell_with_rungs_coherent_read": ["1","1/2"],
        "conditional_actual_original_word_code_Bell_after_inverse_with_rungs_coherent_read": ["1/3","1/6"],
        "source_ordered":str(ready),
        "source_loaded":str(ready/2),
        "source_coherent_success":str(ready/6),
        "source_each_outer_rung_for_Bell":str(ready/12),
        "finite_rectangular_unfiltered":{
            "duration_per_pulse_hbar_over_J":numbers(duration),
            "fixed_word_epsilon_probability":numbers(np.linalg.norm(take @ finite_out[:,0])**2),
            "fixed_word_epsilon_and_work_probabilities":numbers(abs(take @ finite_out[:,0])**2),
            "outer_success_extremes_all_loaded_qubits":numbers(np.linalg.eigvalsh(acceptance)),
            "outer_conditional_Bell_fidelity_to_same_work_code":numbers(conditional_bell),
            "switch_work_extremes_all_loaded_qubits_J":numbers(np.linalg.eigvalsh(switch_work)),
        },
    }


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--check", action="store_true")
    raw = (json.dumps(calculate(), indent=2) + "\n").encode()
    path = HERE / "results.json"
    if args.parse_args().check:
        if path.read_bytes() != raw:
            raise SystemExit("Trimer and work probabilities differ")
    else:
        path.write_bytes(raw)
    print("2291", hashlib.sha256(raw).hexdigest()[:12])
