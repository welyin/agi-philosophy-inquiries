"""Heralded opposite-charge qutrit pair made from six actual descendants of one root."""
import argparse
import hashlib
import itertools
import json
from math import comb
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def close(first, second):
    np.testing.assert_allclose(first, second, rtol=0, atol=2e-13)


def tidy(value):
    return round(float(value), 12)


def tree(root_sign):
    old = runpy.run_path(str(HERE / "../../archive_1818_1854/1824/check.py"))
    birth, _ = old["original"]()
    _, columns = np.linalg.eigh(old["Y"])
    fill = runpy.run_path(str(HERE / "../2004/check.py"))["children"]
    branches = [("", 0, root_sign)]
    phase = 1
    for _ in range(4):
        next_leaves = []
        for address, role, sign in branches:
            v = columns[:, sign]
            pair = np.kron(v, columns[:, 1-sign])
            amplitude = np.vdot(pair, birth @ v)
            close(birth @ v, amplitude*pair)
            phase *= amplitude
            left, right = fill(role, 0)
            next_leaves.extend(((address+"L", left, sign), (address+"R", right, 1-sign)))
        branches = next_leaves
    close(abs(phase), 1)
    return branches, phase


def word_index(sequence):
    return sum(bit << i for i, bit in enumerate(sequence))


def prepared_leaf_pairs(sign):
    # Order each side by the actual addresses, determined before choosing the root sign.
    leaves, phase = tree(sign)
    standard, _ = tree(1)
    source = {addr: bit for addr, role, bit in leaves if role == 3}
    packets = [[addr for addr, role, bit in standard if role == 3 and bit == selector]
               for selector in (1, 0)]
    assert [len(p) for p in packets] == [3, 3]
    vectors = [np.zeros((2, 2), complex) for _ in range(3)]
    for i, (left, right) in enumerate(zip(*packets)):
        a, b = source[left], source[right]
        assert a == sign and b == 1-sign
        vectors[i][a, b] = 1/np.sqrt(2)
        vectors[i][b, a] = -1j/np.sqrt(2)
    state = np.zeros((8, 8), complex)
    for bits in itertools.product(range(2), repeat=3):
        comp = tuple(1-x for x in bits)
        amplitude = np.prod([gate[x, y] for gate, x, y in zip(vectors, bits, comp)])
        state[word_index(bits), word_index(comp)] = phase*amplitude
    return state, phase, packets


def block(state, weight):
    positions = [x for x in range(8) if x.bit_count() == weight]
    return state[np.ix_(positions, [7-x for x in positions])]


def calculate():
    plus, phip, packets = prepared_leaf_pairs(1)
    minus, phim, _ = prepared_leaf_pairs(0)
    sectors = {}
    for weight in range(4):
        d = comb(3, weight)
        p = d/8
        first = block(plus, weight)
        second = block(minus, weight)
        for matrix in (first, second):
            close(matrix, matrix[0,0]*np.eye(d))
            close(np.linalg.norm(matrix)**2, p)
            close(matrix @ matrix.conj().T / p, np.eye(d)/d)
        relative = (second[0,0]/phim)/(first[0,0]/phip)
        close(relative, (-1j)**(2*weight-3))
        sectors[str(weight)] = {"probability": p, "schmidt_rank": d,
                                "relative_minus_root_phase_after_original_tree":
                                    [tidy(relative.real), tidy(relative.imag)]}
    accepted = block(plus, 1)
    # A calibrated root input gives an accessible, non-unit-efficiency Bell test:
    # invert the three partial exchanges, then check the actual input sign word.
    transposition = np.eye(3)[[1, 0, 2]]
    results = {}
    for theta in (0, np.pi/8, np.pi/4, np.pi/2):
        gate = np.cos(theta)*np.eye(3)-1j*np.sin(theta)*transposition
        ports = {}
        for name, right in (("same_duration", gate), ("opposite_generator", gate.conj())):
            moved = gate @ accepted @ right.T
            joint_click = abs(np.vdot(accepted, moved))**2
            fidelity = joint_click/(3/8)**2
            expect = (5+4*np.cos(4*theta))/9 if name=="same_duration" else 1
            close(fidelity, expect)
            ports[name] = {"conditional_Bell_fidelity": tidy(fidelity),
                           "per_root_one_sign_sector_and_input_word_click": tidy(joint_click)}
        results[str(tidy(theta/np.pi))] = ports
    # If the preparation copies a position label outside, the coherent projection detects it.
    dark_joint = sum(abs(accepted[i,i])**4 for i in range(3))
    close(dark_joint, (3/8)**2/3)
    phase_gate = np.diag(np.exp(-1j*np.array([.21, -.21, -.21])))
    close(phase_gate @ accepted @ phase_gate.conj().T, accepted)
    return {"depth": 4, "births_and_new_carriers": 15, "ordered_low_and_high_packets": packets,
            "spectator_leaves": 10, "local_count_outcomes": sectors,
            "accepted_for_either_announced_orientation": .75, "pair_gates": results,
            "dephased_same_counts_joint_click": tidy(dark_joint)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = (json.dumps(calculate(), indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if args.check:
        if path.read_bytes() != result:
            raise SystemExit("Colour-pair witness changed")
    else:
        path.write_bytes(result)
    print("2009 independent", hashlib.sha256(result).hexdigest()[:12])
