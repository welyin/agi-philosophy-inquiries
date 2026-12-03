"""Load a partnered word, collect binding energy and recover the same physical code."""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def check():
    words = list(permutations(range(3)))
    eye = np.eye(6)
    address = np.array(words)
    swaps = []
    for i, j in ((0, 1), (1, 2), (0, 2)):
        moved = address.copy()
        moved[:, [i, j]] = moved[:, [j, i]]
        swaps.append(eye[:, [words.index(tuple(w)) for w in moved]])
    h = sum(swaps)
    s = np.ones(6) / np.sqrt(6)
    signs = [(-1)**sum(a>b for i,a in enumerate(w) for b in w[i+1:]) for w in words]
    e = np.array(signs) / np.sqrt(6)
    pos, neg = np.outer(s, s), np.outer(e, e)
    middle = eye-pos-neg
    np.testing.assert_allclose(h, 3*(pos-neg), atol=1e-14)
    word_code = eye[:, :2]
    assert words[:2] == [(0, 1, 2), (0, 2, 1)]
    np.testing.assert_allclose(word_code.T @ middle @ word_code, 2*np.eye(2)/3, atol=1e-14)

    # Loading is a distinct contract. The second gate is not free with fixed H on.
    bit, flip = np.eye(2), np.array([[0, 1], [1, 0]])
    load_swap = np.kron(np.diag([1, 0]), eye)+np.kron(np.diag([0, 1]), swaps[1])
    selected = np.diag((address[:, 1] == 2).astype(float))
    clear_root = np.kron(bit, eye-selected)+np.kron(flip, selected)
    source = np.kron(bit, word_code[:, :1])
    loaded = clear_root @ load_swap @ source
    np.testing.assert_allclose(loaded, np.kron(bit[:, :1], word_code))
    root_h = np.kron(bit, h)
    np.testing.assert_allclose(source.T @ root_h @ source, np.zeros((2,2)))
    np.testing.assert_allclose(loaded.T @ root_h @ loaded, flip)
    np.testing.assert_allclose(root_h @ load_swap, load_swap @ root_h)
    assert np.linalg.norm(root_h @ clear_root-clear_root @ root_h) > 1
    accept_plus = np.kron(np.ones((1, 2))/np.sqrt(2), eye) @ load_swap @ source
    np.testing.assert_allclose(accept_plus, word_code/np.sqrt(2))

    ledger = np.eye(4)  # 0, 3a, 3b, 6
    prices = np.array([0, 3, 3, 6])
    total_h = np.kron(h, ledger)+np.kron(eye, np.diag(prices))
    def pulse(word, low, high):
        diagonal = np.diag(np.sum(address == word, axis=1)-1)
        down = middle @ diagonal @ pos + neg @ diagonal @ middle
        up_bank = np.outer(ledger[:, high], ledger[:, low])
        a = np.kron(down, up_bank)+np.kron(down.T, up_bank.T)
        np.testing.assert_allclose(a@a@a, a, atol=2e-14)
        np.testing.assert_allclose(total_h@a, a@total_h, atol=1e-14)
        u = np.eye(24)-1j*a-a@a
        np.testing.assert_allclose(u.conj().T@u, np.eye(24), atol=2e-14)
        return u

    first = pulse(words[0], 0, 1)
    second = pulse(words[1], 0, 2)
    third = pulse(words[0], 1, 3)
    circuit = third @ second @ first
    start = np.kron(word_code, ledger[:, :1])
    out = circuit @ start
    inner_bank = np.kron(e[None, :], ledger) @ out
    np.testing.assert_allclose(inner_bank.conj().T@inner_bank, bit, atol=2e-14)
    np.testing.assert_allclose(out, np.kron(e[:, None], inner_bank), atol=2e-14)
    np.testing.assert_allclose(circuit.conj().T@out, start, atol=2e-14)
    probabilities = np.sum(abs(inner_bank)**2, axis=1)/2  # untouched Bell reference
    np.testing.assert_allclose(probabilities, np.array([1,2,2,1])/6, atol=2e-14)

    # Pointer overlaps seen by tracing an independently retained spatial/energy record.
    def roundtrip_after_read(gram):
        marker_spectrum, vectors = np.linalg.eigh(gram)
        assert min(marker_spectrum) > -1e-12
        marker = vectors * np.sqrt(np.maximum(marker_spectrum, 0))
        target = start.T.reshape(-1)/np.sqrt(2)
        fidelity = 0
        for column in marker.T:
            marked = np.kron(eye, np.diag(column)) @ out
            returned = (circuit.conj().T @ marked).T.reshape(-1)/np.sqrt(2)
            fidelity += abs(np.vdot(target, returned))**2
        return float(fidelity)
    gaps = (prices[:, None]-prices[None, :])/3
    rows = []
    for overlap in (0, .25, .5, .9, 1):
        gram = overlap**(gaps**2)
        actual = roundtrip_after_read(gram)
        prediction = .5 + 4*overlap/9 + overlap**4/18
        np.testing.assert_allclose(actual, prediction, atol=1e-14)
        rows.append([overlap, round(actual, 12)])
    fully_read = roundtrip_after_read(ledger)
    np.testing.assert_allclose(fully_read, 5/18, atol=1e-14)
    # In the one-direction receiver, the two exterior work states encode plus/minus.
    # Projecting back to these two shells gives at most 1/3 joint overlap with
    # the original code for each normalized vector in that code.
    np.testing.assert_allclose(word_code.T @ (pos+neg) @ word_code, bit/3, atol=1e-14)
    # Finite pulses with always-on drift and raw local occupations. The reverse
    # operation uses the same positive free Hamiltonian with opposite couplings.
    def rectangular(word, low, high, strength):
        occupation = np.diag(np.sum(address == word, axis=1)-1)
        step = np.outer(ledger[:, high], ledger[:, low])
        energies, modes = np.linalg.eigh(total_h + strength*np.kron(occupation, step+step.T))
        return (modes*np.exp(-1j*energies*np.pi/(2*abs(strength)))) @ modes.T
    edges = [(words[0], 0, 1), (words[1], 0, 2), (words[0], 1, 3)]
    bare = start.copy()
    for z, low, high in edges:
        bare = rectangular(z, low, high, .03) @ bare
    bare_final = bare
    return_bare = bare.copy()
    for z, low, high in reversed(edges):
        return_bare = rectangular(z, low, high, -.03) @ return_bare
    def spectrum(mat):
        return np.round(np.linalg.eigvalsh((mat+mat.conj().T)/2), 12).tolist()
    singlet_range = spectrum(bare_final.conj().T @ np.kron(neg, ledger) @ bare_final)
    work_range = spectrum(bare_final.conj().T@total_h@bare_final - start.T@total_h@start)
    bare_bell_return = abs(np.trace(start.T @ return_bare)/2)**2
    assert singlet_range[0] > .99 and bare_bell_return > .99
    assert work_range[0] < 0 < work_range[1]
    raw = Fraction(81, 16384)
    return {"strong_loading_requires_active_control_against_the_fixed_exchange": True,
            "paid_neutral_root_plus_flag_probability": "1/2",
            "needed_middle_receiver_directions": 2,
            "receiver_levels_J": prices.tolist(),
            "event_bank_probabilities_for_an_untouched_Bell_reference": ["1/6","1/3","1/3","1/6"],
            "mean_received_exchange_energy_J": round(float(prices@probabilities), 12),
            "payable_mean_energy_for_exact_active_load_plus_and_minus_J": [1,-1],
            "finite_unfiltered_g_0p03_J":{
                    "all_input_singlet_probability_range": singlet_range,
                    "bare_energy_change_range_for_all_inputs_in_J": work_range,
                    "true_Bell_word_empty_work_return_with_opposite_pulses":
                            round(float(bare_bell_return), 12)},
            "complete_Bell_word_and_empty_bank_return_vs_adjacent_pointer_overlap": rows,
            "return_if_every_energy_and_middle_label_is_published": round(fully_read, 12),
            "old_tree_explicit_weak_loader_and_three_pulse_binding": str(raw/2),
            "old_tree_active_loader_and_three_pulse_binding": str(raw),
            "all_source_factors_exclude_unmeasured_controller_and_apparatus_efficiencies": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = (json.dumps(check(), indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        if path.read_bytes() != data:
            raise SystemExit("Changed trimer loading, work receiver or return prediction.")
    else:
        path.write_bytes(data)
    print("2291 independent", sha256(data).hexdigest()[:12])
