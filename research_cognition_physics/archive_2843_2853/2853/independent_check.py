"""Finite colour arrays for four balanced sources and the physical baryon bra."""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def alternating_three():
    tensor = np.zeros((3, 3, 3))
    for perm in itertools.permutations(range(3)):
        inversions = sum(perm[i] > perm[j] for i in range(3) for j in range(i + 1, 3))
        tensor[perm] = (-1) ** inversions / math.sqrt(6)
    return tensor


def physical_sources():
    permutations = list(itertools.permutations(range(4)))
    matrix = np.zeros((3 ** 8, len(permutations)))
    for colors in itertools.product(range(3), repeat=4):
        for index, perm in enumerate(permutations):
            anti = tuple(colors[j] for j in perm)
            address = np.ravel_multi_index(colors + anti, (3,) * 8)
            matrix[address, index] = 1 / (9 * math.sqrt(len(permutations)))
    return matrix


def five_slot_basis(epsilon):
    five = np.zeros((3 ** 5, 4))
    for colors in itertools.product(range(3), repeat=5):
        row = np.ravel_multi_index(colors, (3,) * 5)
        for k in range(4):
            remaining = tuple(colors[j] for j in range(4) if j != k)
            if colors[k] == colors[4]:
                five[row, k] = epsilon[remaining] / math.sqrt(3)
    vectors, singulars, _ = np.linalg.svd(five, full_matrices=False)
    assert sum(singulars > 1e-10) == 3
    return vectors[:, :3]


def transfer_probability(up, down, swap):
    # Four pair creations (uuu,d), three subsequent matched contractions (uu,d).
    return swap ** 6 * up ** 5 * down ** 2 / (2 * 81 * 27)


def run():
    epsilon = alternating_three()
    source = physical_sources()
    gram, labels = np.linalg.eigh(source.T @ source)
    active = gram > 1e-10
    assert sum(active) == 23
    np.testing.assert_allclose(min(gram[active]), 1 / 81, atol=3e-15)
    code = (source @ labels[:, active]) / np.sqrt(gram[active])
    five = five_slot_basis(epsilon)
    projected = np.einsum("ijklmpqrv,pqr->ijklmv", code.reshape((3,) * 8 + (23,)),
                          epsilon).reshape(3 ** 5, 23) / math.sqrt(27)
    gram5 = projected @ projected.T
    residual = np.linalg.norm(gram5 - five @ five.T / 27)
    assert residual < 4e-15
    np.testing.assert_allclose(gram5[0, 0], 0.0, atol=1e-15)
    # A concrete external partner shares two orthogonal multiplicity directions.
    initial = np.column_stack([five[:, 0], 1j * five[:, 1]]) / math.sqrt(2)
    received = projected.T @ initial
    through = projected @ received
    np.testing.assert_allclose(through, initial / 27, atol=5e-16)
    # Rounded down from the previous independent and primary resource contracts.
    lower = transfer_probability(.24976, .24988, .99999999999998)
    nominal = transfer_probability(.25, .25, 1.0)
    # Gauge flux can distinguish histories even when each colourless receipt passes.
    # An unread orthogonal multiplicity log dephases an entangled two-word input.
    return {"balanced_rank": int(sum(active)), "smallest_active_gram_probability": float(min(gram[active])),
            "contracted_effect_frobenius_error": float(residual), "received_colour_rank": five.shape[1],
            "conditional_colour_factor": float(np.linalg.norm(received) ** 2),
            "nominal_one_way_probability": nominal, "one_way_rounded_lower": lower,
            "two_way_rounded_lower_for_restocked_runs": lower ** 2,
            "success_amplitude_lower": math.sqrt(lower), "bell_fidelity_if_multiplicity_leaks": .5}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    path = HERE / "independent_results.json"
    data = run()
    if parser.parse_args().write:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    else:
        past = json.loads(path.read_text(encoding="utf8"))
        assert data.keys() == past.keys()
        for key in data:
            np.testing.assert_allclose(data[key], past[key], rtol=2e-12, atol=2e-15)
    print("2853 independent: four-source Gram, epsilon contraction and entangled return verified")
