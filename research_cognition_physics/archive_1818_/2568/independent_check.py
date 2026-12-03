"""All-start two-probe readout on the exact total-two shell of two boson modes."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rnd(x):
    x = round(float(x), 10)
    return x if x else 0.0


def pulse(basis, detector, phase, angle):
    """Exponentiate the bright-mode JC generator on the entire conserved shell."""
    lookup = {v: i for i, v in enumerate(basis)}
    creation = np.zeros((len(basis), len(basis)), dtype=complex)
    for j, word in enumerate(basis):
        if word[2 + detector]:
            continue
        for arm, factor in enumerate([1, np.exp(1j * phase)]):
            if word[arm] == 0:
                continue
            target = list(word)
            target[arm] -= 1
            target[2 + detector] = 1
            creation[lookup[tuple(target)], j] += factor * math.sqrt(word[arm] / 2)
    values, vec = np.linalg.eigh(creation + creation.conj().T)
    return (vec * np.exp(-1j * angle * values)) @ vec.conj().T


def lower_moments(eta):
    # Only the density *difference* has support |20>,|02>. Cutoff 5 is enough
    # for every ordered word through degree three with those initial/final occupations.
    dimension = 6
    a = np.diag(np.sqrt(np.arange(1, dimension)), 1)
    operators = [np.kron(a, np.eye(dimension)), np.kron(np.eye(dimension), a)]
    operators += [entry.T for entry in operators]
    i, j = 2 * dimension, 2
    largest = 0
    for degree in range(4):
        for word in itertools.product(operators, repeat=degree):
            product = np.eye(dimension * dimension)
            for letter in word:
                product = product @ letter
            largest = max(largest, abs(eta * (product[i, j] + product[j, i])))
    return largest


def calculate():
    ratio = 0.5
    vacuum = (1 - ratio) ** 2
    p = vacuum * ratio ** 2
    eta = p
    rho = p * np.eye(3, dtype=complex)
    rho[0, 2] = rho[2, 0] = eta
    basis = [(n, m, x, y) for n, m, x, y in itertools.product(range(3), range(3), range(2), range(2))
             if n + m + x + y == 2]
    cold = [basis.index((2, 0, 0, 0)), basis.index((1, 1, 0, 0)), basis.index((0, 2, 0, 0))]
    received = basis.index((0, 0, 1, 1))
    rows = {}
    for name, phase in [("0", 0), ("pi_over_4", math.pi / 4), ("pi_over_2", math.pi / 2)]:
        forward = pulse(basis, 1, phase, math.pi / 2) @ pulse(basis, 0, phase, math.pi / (2 * math.sqrt(2)))
        assert np.allclose(forward.conj().T @ forward, np.eye(len(basis)))
        amplitude = forward[received, cold]
        probability = (amplitude @ rho @ amplitude.conj()).real
        reverse = np.vdot(amplitude, amplitude).real * vacuum
        assert np.isclose(probability, p + eta * math.cos(2 * phase) / 2)
        assert np.isclose(reverse, vacuum)
        rows[name] = {"forward": rnd(probability), "reverse": rnd(reverse),
                      "ratio": rnd(probability / reverse)}
    return {
        "one_mode_Gibbs_q": ratio, "two_mode_vacuum": vacuum,
        "each_diagonal_in_field_total_two_shell": p, "coherence_eta": eta,
        "perturbed_shell_eigenvalues": [rnd(v) for v in np.linalg.eigvalsh(rho)],
        "max_difference_over_all_field_words_of_degree_below_four": rnd(lower_moments(eta)),
        "all_start_two_receiver_rates": rows, "control_all_phases_forward": p,
        "control_all_phases_reverse": vacuum, "control_two_receipt_ratio": ratio ** 2,
        "entropy_deficit_nats_at_max_coherence": rnd(2 * p * math.log(2)),
        "isothermal_reversible_external_cost_in_gap_units": rnd(2 * p * math.log(2) / -math.log(ratio)),
        "reported_experimental_rates": False
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = json.dumps(calculate(), indent=2, sort_keys=True) + "\n"
    file = HERE / "independent_results.json"
    if args.check:
        if file.read_text(encoding="utf-8") != result:
            raise SystemExit("stored results differ")
    else:
        with file.open("w", encoding="utf-8", newline="\n") as f:
            f.write(result)
    print("PASS 2568 independent " + hashlib.sha256(result.encode("utf-8")).hexdigest()[:12])
