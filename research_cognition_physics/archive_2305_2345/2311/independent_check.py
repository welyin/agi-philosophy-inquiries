"""Resolved three-bin payments and coherent return in the archived 16-quantum run."""
import argparse
import hashlib
import json
from functools import lru_cache
from math import asin, comb, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
P = 1 / 14


@lru_cache(maxsize=None)
def middle(total):
    # Basis |k> has k quanta in W and total-k in R.
    links = np.sqrt((np.arange(total) + 1) * np.arange(total, 0, -1))
    hopping = np.diag(links, 1) + np.diag(links, -1)
    eigenvalues, vectors = np.linalg.eigh(hopping)
    return (vectors * np.exp(-1j * asin(sqrt(P)) * eigenvalues)) @ vectors.T


@lru_cache(maxsize=None)
def contact(total, box):
    # Phase-corrected full swap, the square of a balanced pulse with local phases.
    swap = np.eye(total + 1, dtype=complex)[::-1]
    if total == 3:
        if box == "dark":
            return np.eye(4, dtype=complex)
        if box == "sign":
            return -swap
        if box == "partial":
            # U_out = L swap on this shell. L mixes the desired W=2 with W=1.
            rotation = np.eye(4, dtype=complex)
            rotation[1:3, 1:3] = np.array([[.8, -.6], [.6, .8]])
            rotation[:, 2] *= np.exp(.73j)
            return (rotation @ swap).conj().T
    return swap


def couple(state, pair, matrix_for, inverse=False):
    output = {}
    first, second = pair
    for basis, amplitude in state.items():
        count = basis[first] + basis[second]
        matrix = matrix_for(count)
        if inverse:
            matrix = matrix.conj().T
        for n_final, factor in enumerate(matrix[:, basis[first]]):
            if abs(factor) > 1e-14:
                modified = list(basis)
                modified[first], modified[second] = n_final, count - n_final
                target = tuple(modified)
                output[target] = output.get(target, 0j) + factor * amplitude
    return output


def run(state, box, reverse=False):
    outer = lambda count: contact(count, box)
    state = couple(state, (0, 2), outer)
    state = couple(state, (0, 1), middle, inverse=reverse)
    return couple(state, (0, 2), outer, inverse=True)


def near(left, right):
    np.testing.assert_allclose(left, right, atol=2e-12, rtol=0)


def norm2(state):
    return sum(abs(x) ** 2 for x in state.values())


def replay():
    predecessor = json.loads((HERE.parent / "2310" / "results.json").read_bytes())
    stock = tuple(predecessor["optional_old_two_mode_comparator"]["initial_W_R_H"])
    assert stock == (2, 14, 0)
    q = comb(14, 1) * P * (1-P)**13
    assert abs(q - predecessor["extra_exchange"]["p_one_quantum"]) < 5e-11
    numerical = {}
    for box in ["linear", "dark", "sign", "partial"]:
        for n in range(17):
            u = contact(n, box)
            near(u.conj().T @ u, np.eye(n + 1))
            if n != 3:
                near(u, contact(n, "linear"))
        state = {stock: 1.}
        final = run(state, box)
        near(norm2(final), 1)
        assert all(sum(key) == 16 for key in final)
        receipt = sum(abs(v)**2 for (w, r, h), v in final.items() if r == 13)
        actual = abs(final.get((2, 13, 1), 0j))**2
        unloaded = contact(3, box).conj().T
        amplitude = unloaded[2, 1]
        near([receipt, actual], [q, q * abs(amplitude)**2])
        echo = run(final, box, reverse=True)
        near(abs(echo[stock])**2, 1)
        # Partner P absorbs one unit in the W=1 arm so both terms have energy 16.
        bell = {(1, 14, 0, 1): 1/sqrt(2), (2, 14, 0, 0): 1/sqrt(2)}
        output = run(bell, box)
        assert all(sum(key) == 16 for key in output)
        scores = []
        for analyzer in (1., 1j):
            overlap = (output.get((1, 13, 1, 1), 0j)
                       + analyzer.conjugate() * output.get((2, 13, 1, 0), 0j))
            score = abs(overlap)**2 / (2*q)
            near(score, abs(1 + analyzer.conjugate() * amplitude)**2 / 4)
            scores.append(score)
        recovered = (4*np.array(scores) - 1 - actual/receipt) / 2
        near(recovered, [amplitude.real, amplitude.imag])
        numerical[box] = {
            "R13": round(receipt, 11),
            "W2_R13_H1": round(actual, 11),
            "self_echo": round(abs(echo[stock])**2, 11),
            "partner_scores_given_R13": [round(s, 11) for s in scores],
            "three_quanta_amplitude_re_im": [round(v, 11) + 0. for v in recovered],
        }
    near(numerical["dark"]["partner_scores_given_R13"], [.25, .25])
    near(numerical["sign"]["partner_scores_given_R13"], [0., .5])
    return {
        "initial_W_R_H": stock, "R13_probability_given_preparation": round(q, 11),
        "fully_tested_low_occupations": [0, 1, 2],
        "all_differences_localized_to_W_plus_H": 3,
        "tested_boxes": numerical, "physical_measurements": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(replay(), sort_keys=True, indent=2) + "\n").encode()
    output = HERE / "independent_results.json"
    if args.check:
        if raw != output.read_bytes():
            raise SystemExit("2311 independent result changed")
    else:
        output.write_bytes(raw)
    print("2311 independent", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
