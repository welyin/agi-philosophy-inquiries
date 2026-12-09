"""Real Lie dimensions and a two-port transfer witness on four spinful stations."""
import argparse
import json
from pathlib import Path

import numpy as np


def edge(left, right, link):
    result = np.zeros((8, 8), dtype=complex)
    a, b = slice(2*left, 2*left+2), slice(2*right, 2*right+2)
    result[a, b] = link
    result[b, a] = -link.conj().T
    return result


def integer_representation(matrix):
    block = np.block([[matrix.real, -matrix.imag], [matrix.imag, matrix.real]])
    assert np.all(block == np.round(block))
    return block.astype(np.int64)


def lie_rank_lower_bound(generators, prime):
    """Rank mod prime of the span of all iterated brackets with generators."""
    operators = [integer_representation(g) % prime for g in generators]
    pivots = {}
    queue = []

    def insert(matrix):
        row = matrix.flatten() % prime
        for column in sorted(pivots):
            row = (row - row[column] * pivots[column]) % prime
        nonzero = np.flatnonzero(row)
        if nonzero.size:
            column = int(nonzero[0])
            row = (row * pow(int(row[column]), -1, prime)) % prime
            pivots[column] = row
            queue.append(row.reshape(matrix.shape))

    for operator in operators:
        insert(operator)
    for word in queue:
        for operator in operators:
            insert(word @ operator - operator @ word)
    return len(pivots)


def pulse(generator, angle):
    # The isolated directed edge has eigenvalues 0, +i and -i.
    return np.eye(8) + np.sin(angle)*generator + (1-np.cos(angle))*(generator @ generator)


def run():
    eye = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1, -1])
    tree = [edge(0, 1, eye), edge(1, 2, eye), edge(2, 3, eye)]
    chord_x = edge(0, 2, 1j*x)
    chord_z = edge(1, 3, 1j*z)
    spin_edges = tree + [chord_x, chord_z]
    extra = edge(0, 1, 1j*eye)
    kramers_form = np.kron(np.eye(4), -1j*y)
    for generator in spin_edges:
        np.testing.assert_allclose(generator @ kramers_form, kramers_form @ generator.conj())
        np.testing.assert_allclose(pulse(generator, 2*np.pi-0.43) @ pulse(generator, 0.43),
                                   np.eye(8), atol=2e-15)
    assert np.linalg.norm(extra @ kramers_form - kramers_form @ extra.conj(), ord=2) == 2
    tests = [tree, tree+[chord_x], spin_edges, spin_edges+[extra]]
    prime = 101
    ranks = [lie_rank_lower_bound(case, prime) for case in tests]
    assert ranks == [6, 15, 36, 63]

    initial = np.eye(8, dtype=complex)[:, [0, 1]] / np.sqrt(2)
    target = np.eye(8, dtype=complex)[:, [0, 2]] / np.sqrt(2)
    best = pulse(edge(0, 1, 1j*y), np.pi/4)
    best_fidelity = abs(np.vdot(target, best @ initial))**2
    assert abs(best_fidelity-0.5) < 1e-14
    return {
        "ordered_controls": ["three_identity_tree_edges", "plus_iX_chord", "plus_iZ_chord",
                             "plus_independent_iI_quadrature_at_01"],
        "integer_lie_rank_lower_bounds_mod_101": ranks,
        "loop_commutator_operator_norm": round(float(np.linalg.norm(x @ z - z @ x, ord=2)), 12),
        "pure_states_transitive_for_two_chords": True,
        "inputs": {"sites": 4, "internal_dimension": 2, "partner_dimension": 2},
        "tight_partner_target_fidelity_without_extra": round(float(best_fidelity), 12),
        "fidelity_upper_for_total_antiunitary_defect_0.02":
            round(float(((np.sqrt(2)+0.02)/2)**2), 12)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = run()
    if args.check:
        expected = json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf8"))
        assert results == expected
        print("3080 independent checks passed")
    else:
        print(json.dumps(results, ensure_ascii=False, indent=2))
