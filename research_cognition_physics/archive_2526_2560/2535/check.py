"""A physical internal-weak exchange on a six-packet determinant."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def alternating_tensor(dim):
    tensor = np.zeros((dim,) * dim)
    for order in itertools.permutations(range(dim)):
        inversions = sum(x > y for j, x in enumerate(order) for y in order[j + 1:])
        tensor[order] = (-1) ** inversions / math.sqrt(math.factorial(dim))
    return tensor


def weak_doublet_projector():
    identity = np.eye(8).reshape(2, 2, 2, 8)
    symmetric = sum(identity.transpose(p + (3,)).reshape(8, 8)
                    for p in itertools.permutations(range(3))) / 6
    return np.eye(8) - symmetric


def rounded(value):
    return float(f"{value:.10g}") if abs(value) > 1e-13 else 0.


def norm_squared(state):
    return np.vdot(state, state).real


def report():
    params = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    # Order six color axes before six weak axes, and contract the prepared
    # color singlet in each triple. Keep the absolute probability.
    determinant = alternating_tensor(6).reshape((3, 2) * 6)
    axes = tuple(range(0, 12, 2)) + tuple(range(1, 12, 2))
    color_by_weak = determinant.transpose(axes).reshape(27, 27, 64)
    epsilon = alternating_tensor(3).ravel()
    start = np.einsum("i,j,ijk->k", epsilon, epsilon, color_by_weak)
    p_color = norm_squared(start)
    doublet = weak_doublet_projector()
    accept = np.kron(doublet, doublet)
    assert np.allclose(accept @ start, 0.)
    assert np.isclose(p_color, 1/5)

    # Physical swaps only on the weak factor. U(1), color and space labels are fixed.
    eye = np.eye(64)
    swaps = [eye.reshape((2,) * 6 + (64,)).swapaxes(i, j).reshape(64, 64)
             for i in params["left_triple"] for j in params["right_triple"]]
    columns = np.array([accept @ (swap @ start) for swap in swaps])
    gram = columns @ columns.T
    centering = np.eye(3) - np.ones((3, 3)) / 3
    assert np.allclose(gram, (2/5) * np.kron(centering, centering))
    single_bond = []
    for angle in params["single_exchange_pulse_radians"]:
        state = np.cos(angle) * start - 1j * np.sin(angle) * (swaps[0] @ start)
        p = norm_squared(accept @ state)
        assert np.isclose(p, (8/45) * np.sin(angle) ** 2)
        single_bond.append(rounded(p))

    tag = columns[0] / np.sqrt(gram[0, 0])
    reverse = [rounded(abs(np.vdot(start, swaps[i] @ tag)) ** 2) for i in (0, 1, 4)]
    assert np.allclose(reverse, [8/45, 2/45, 1/90])
    duration = params["dimensionless_dwell"]
    tests = {}
    for name, coefficients in params["interaction_witnesses"].items():
        couplings = np.array(coefficients)
        h = sum(c * swap for c, swap in zip(couplings.ravel(), swaps))
        leakage = norm_squared(accept @ (h @ start))
        predicted = (2/5) * np.linalg.norm(centering @ couplings @ centering) ** 2
        assert np.isclose(leakage, predicted)
        energies, basis = np.linalg.eigh(h)
        evolved = basis @ (np.exp(-1j * duration * energies) * (basis.T @ start))
        p = norm_squared(accept @ evolved)
        if predicted < 1e-20:
            assert p < 1e-24
            remainder = h @ start - (start @ h @ start / p_color) * start
            assert np.linalg.norm(remainder) < 1e-12
        tests[name] = {"quadratic_probability_coefficient": rounded(leakage),
                       "probability_at_specified_time": rounded(p)}
    return {"color_pair_singlet_probability": rounded(p_color),
            "direct_weak_doublet_pair_probability": rounded(norm_squared(accept @ start)),
            "independent_cross_bond_directions": int(np.linalg.matrix_rank(gram, tol=1e-12)),
            "single_exchange_target_probabilities": single_bond,
            "conditional_reverse_same_one_or_two_changed_slots": reverse,
            "coupling_checks": tests}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    data = (json.dumps(report(), indent=2) + "\n").encode()
    path = HERE / "results.json"
    if cli.parse_args().check:
        assert path.read_bytes() == data
        print("2535 main", hashlib.sha256(data).hexdigest()[:12])
    else:
        path.write_bytes(data)
