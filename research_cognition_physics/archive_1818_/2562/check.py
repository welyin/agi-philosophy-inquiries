"""Verify the finite-memory supply example using complex CP maps and Pauli coordinates."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def canonical(value):
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def number(x):
    x = round(float(x), 12)
    return x if x else 0.0


def calculate():
    params = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))["model"]
    strength = params["branch_strength"]
    signs = params["outcomes"]
    identity = np.eye(2, dtype=complex)
    paulis = [identity, np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]),
              np.diag([1, -1])]

    def branch(matrix, sign):
        cycle = sum(np.trace(matrix @ p) * paulis[(i + 1) % 4] / 2
                    for i, p in enumerate(paulis))
        return (np.trace(matrix) * identity / 2 + sign * strength * cycle) / 2

    choi_spectra = []
    for sign in signs:
        units = [[np.outer(identity[i], identity[j]) for j in range(2)] for i in range(2)]
        choi = np.block([[branch(units[i][j], sign) for j in range(2)] for i in range(2)])
        eigenvalues = np.linalg.eigvalsh(choi)
        assert min(eigenvalues) >= -1e-12
        choi_spectra.append([number(x) for x in eigenvalues])
    for p in paulis:
        assert np.allclose(sum(branch(p, sign) for sign in signs), np.trace(p) * identity / 2)

    layers = [{(): identity / 2}]
    for _ in range(4):
        layers.append({word + (s,): branch(state, s)
                       for word, state in layers[-1].items() for s in signs})
    ranks, tv = [], []
    reachable = []
    for n, layer in enumerate(layers):
        differences = []
        for word, state in layer.items():
            prob = np.trace(state).real
            ideal = 2 ** (-n)
            expected = ideal * (1 + (strength ** 4 * math.prod(word) if n == 4 else 0))
            assert abs(prob - expected) < 1e-12
            reachable.append([np.trace(p @ state).real for p in paulis] + [ideal])
            differences.append(abs(prob - ideal))
        ranks.append(int(np.linalg.matrix_rank(np.array(reachable), tol=1e-12)))
        tv.append(number(sum(differences) / 2))
    assert ranks == [1, 2, 3, 4, 5]
    parity = sum(math.prod(w) * np.trace(state).real for w, state in layers[4].items())
    plus = np.array([1, 0, 0, 1]) / math.sqrt(2)
    minus = np.array([1, 0, 0, -1]) / math.sqrt(2)
    xx = np.kron(paulis[1], paulis[1])
    assert np.isclose(np.vdot(plus, xx @ plus), 1) and np.isclose(np.vdot(minus, xx @ minus), -1)
    # A first public Z reading on the memory half of a conserved initial Bell pair.
    joint = np.abs(plus.reshape(2, 2)) ** 2
    reference_tv = np.sum(np.abs(joint - np.full((2, 2), 0.25))) / 2
    eps = params["one_use_bad_probability"]
    n = params["coherent_error_repetitions"]
    return {
        "reachable_dimensions_through_length_0_to_4": ranks,
        "choi_spectra_in_minus_plus_order": choi_spectra,
        "word_total_variation_lengths_0_to_4": tv,
        "four_word_all_plus": number(np.trace(layers[4][(1,) * 4]).real),
        "four_bell_xx_product_mean": number(parity),
        "four_even_probability": number((1 + parity) / 2),
        "old_hidden_bell_partner_vs_independent_first_flag_tv": number(reference_tv),
        "iid_error_full_trajectory_tv": {str(k): number(-math.expm1(k * math.log1p(-eps)))
                                         for k in params["finite_horizons"]},
        "coherent_phase_one_use_half_diamond": number(math.sin(math.pi / (2 * n))),
        "coherent_phase_after_n_uses_ideal_overlap_squared": number(abs((1 + np.exp(1j * math.pi)) / 2) ** 2),
        "examples_are_measurements": False
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = canonical(calculate())
    target = HERE / "results.json"
    if args.check:
        if target.read_text(encoding="utf-8") != output:
            raise SystemExit("stored results differ")
    else:
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(output)
    print("PASS 2562 " + hashlib.sha256(output.encode("utf-8")).hexdigest()[:12])
