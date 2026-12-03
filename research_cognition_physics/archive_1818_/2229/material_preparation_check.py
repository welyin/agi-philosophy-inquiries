"""Prepare the four-spin multiplicity material from the 2221 birth columns."""

import argparse
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
import json
from math import atan, cos, sin, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = spec_from_file_location(name, path)
    result = module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def split_column(encoder, root, depth):
    """Keep the complex phase while expanding each actual nonzero column."""
    word, amplitude = (root,), 1.0 + 0j
    for _ in range(depth):
        new_word = []
        for bit in word:
            (row,) = np.flatnonzero(abs(encoder[:, bit]) > 1e-11)
            new_word.extend(divmod(int(row), 2))
            amplitude *= encoder[row, bit]
        word = tuple(new_word)
    assert np.isclose(abs(amplitude), 1)
    return "".join(map(str, word)), amplitude


def swap(left, right):
    return np.eye(16).reshape(2, 2, 2, 2, 16).swapaxes(left, right).reshape(16, 16)


def phase_swap(matrix, angle):
    return cos(angle) * np.eye(16) - 1j * sin(angle) * matrix


def material_preparation():
    tree = module("birth_for_2229", HERE.parent / "2221" / "check.py")
    main = module("exchange_for_2229", HERE / "check.py")
    encoder = tree.birth_encoder()
    code, _ = main.material()
    one = np.eye(16)
    casimir = sum(swap(i, j) for i, j in combinations(range(4), 2))
    p0 = (casimir - 2*one) @ (casimir - 6*one) / 12
    p1 = -casimir @ (casimir - 6*one) / 8
    p2 = casimir @ (casimir - 2*one) / 24
    proj = (p0, p1, p2)
    assert np.allclose(p0, code @ code.T) and np.allclose(sum(proj), one)
    assert [round(np.trace(p)) for p in proj] == [2, 9, 5]
    for p in proj:
        assert np.allclose(p @ p, p)

    words = []
    for depth in (2, 3, 4):
        pair = [split_column(encoder, bit, depth) for bit in (0, 1)]
        words.append([entry[0] for entry in pair])
        assert np.isclose(pair[0][1], pair[1][1])
    v, w = words[0]
    assert [v, w] == ["0110", "1001"]
    assert words[1] == [v+w, w+v] and words[2] == [v+w+w+v, w+v+v+w]
    va, wa = one[:, int(v, 2)], one[:, int(w, 2)]
    compressed = np.column_stack((va, wa)).T @ p0 @ np.column_stack((va, wa))
    assert np.allclose(compressed, np.ones((2, 2))/3)
    weights = [va @ p @ va for p in proj]
    assert np.allclose(weights, [1/3, 1/2, 1/6])
    for j, p in enumerate(proj):
        assert np.allclose(p @ wa, (-1)**j * p @ va)

    pure = sqrt(3) * p0 @ va
    s12, s23 = swap(0, 1), swap(1, 2)
    assert np.allclose(s23 @ pure, pure)
    theta = atan(sqrt(2))
    unitary = s23 @ phase_swap(s12, -theta) @ s23 @ phase_swap(s12, theta)
    other = unitary @ pure
    assert np.allclose(np.vdot(pure, other), 0) and np.allclose(p0 @ other, other)
    rho = (np.outer(pure, pure.conj()) + np.outer(other, other.conj())) / 2
    assert np.allclose(rho, p0/2)

    # The last eight actual leaves are in a two-word subspace. Decode both
    # codewords coherently; the first bit of the remaining word is 1-root.
    modes = [np.eye(256)[:, int(root_word[8:], 2)] for root_word in words[2]]
    rhs_basis = np.column_stack(modes)
    assert np.allclose(rhs_basis.T @ rhs_basis, np.eye(2))
    z_first_leaf = np.repeat([1, -1], 128)
    assert np.allclose(rhs_basis.T @ (z_first_leaf[:, None]*rhs_basis), np.diag([-1, 1]))
    p8cols = np.column_stack([np.kron(p0 @ a, b) for a, b in ((va,wa),(wa,va))])
    assert np.allclose(p8cols.conj().T @ p8cols, np.eye(2)/3)
    # Descendants can be re-routed to the old code order without a spin flip.
    reorder_four = s12 @ swap(2, 3)
    assert np.allclose(reorder_four @ wa, va) and np.allclose(reorder_four @ va, wa)
    for root in (0, 1):
        rerouted = modes[root].reshape(16, 16).T.reshape(256)
        assert np.argmax(rerouted) == int(words[1][root], 2)

    # Eight leaves; perform a scalar exchange-parity measurement on A itself.
    rotated = phase_swap(s12, theta) @ pure
    assert np.allclose(np.vdot(rotated, s23 @ rotated), 0)
    pure_eight = [(one + sign*s23) @ rotated / sqrt(2) for sign in (1, -1)]
    assert np.allclose(sum(np.outer(b, b.conj()) for b in pure_eight), p0)
    assert np.allclose(np.vdot(*pure_eight), 0)
    for sign, target in zip((1,-1), pure_eight):
        instrument = (one + sign*s23)/2 @ phase_swap(s12, theta)
        for first, second, root_codeword in ((va,wa,va),(wa,va,wa)):
            assert np.allclose(np.kron(instrument @ p0 @ first, reorder_four @ second),
                               np.kron(target, root_codeword)/sqrt(6))

    for bit, (projector, rotate) in enumerate(((p0+p2, one), (p1, unitary))):
        env = np.kron(rotate @ pure, sqrt(2)*projector @ va)
        assert np.allclose(np.linalg.norm(env), 1)
        # Material A, material B, and actual remaining code, in that order.
        for root, (first, second) in enumerate(((va,wa), (wa,va))):
            physical = np.kron(rotate @ p0 @ first, projector @ second)
            decoded = rhs_basis.T @ ((z_first_leaf**bit) * modes[root])
            assert np.allclose(np.kron(physical, decoded),
                               np.kron(env, np.eye(2)[:,root])/sqrt(6))
        # A,B,C,D: accept only the same parity on B and C. D is already in
        # the four-leaf birth code with the original ordering and phase.
        normalized_b = sqrt(2)*projector @ va
        abc = np.kron(rotate @ pure, np.kron(normalized_b, normalized_b))
        for first, middle, fourth in ((va,wa,va), (wa,va,wa)):
            triple = np.kron(rotate @ p0 @ first,
                             np.kron(projector @ middle, projector @ middle))
            assert np.allclose(triple, abc/sqrt(12)) and np.allclose(fourth, first)

    # Receipt missing before use of the stored first spin; check smooth and
    # perfect-revival programs of the main calculation without tracing it by fiat.
    for gates in main.devices().values():
        u, vgate = gates
        relative = u.conj().T @ vgate
        a, b = code.T @ pure, code.T @ other
        averaged = (np.vdot(a, relative @ a) + np.vdot(b, relative @ b))/2
        assert np.allclose(averaged, np.trace(relative)/2)

    reject = one-p0
    reject_overlap = float(va @ reject @ wa / (va @ reject @ va))
    assert np.isclose(reject_overlap, -.5)
    return {
        "actual_four_eight_sixteen_leaf_words": words,
        "four_leaf_compressed_effect_eigenvalues": [0, round(2/3, 10)],
        "singlet_triplet_quintet_probabilities": [round(float(x), 10) for x in weights],
        "eight_leaf_pure_singlet_success": round(1/3, 10),
        "sixteen_leaf_accepted_even_odd_unconditional": [round(1/6, 10)] * 2,
        "sixteen_leaf_reject_per_prepared_tree": round(2/3, 10),
        "corrected_identity_channel_Bell_fidelity_given_each_accepted_flag": 1,
        "conditional_material_eigenvalues_on_singlet_multiplicity_if_flag_ignored": [.5, .5],
        "signed_middle_exchange_angle_rad": round(theta, 10),
        "sixteen_leaf_axis_free_same_parity_per_flag": [round(1/12, 10)]*2,
        "sixteen_leaf_axis_free_same_parity_total": round(1/6, 10),
        "eight_leaf_axis_free_exchange_parity_per_flag": [round(1/6, 10)]*2,
        "eight_leaf_axis_free_exchange_parity_total": round(1/3, 10),
        "eight_leaf_single_pulse_about_swap12_rad": round(theta, 10),
        "Bell_fidelity_after_coarse_reject_and_discard_best_known_phase": .75,
        "reject_sector_resolved_corrected_residual_Bell_fidelity": 1
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    payload = json.dumps(material_preparation(), indent=2) + "\n"
    path = HERE / "material_preparation_results.json"
    if options.check:
        if path.read_text(encoding="utf-8") != payload:
            raise SystemExit("material preparation replay mismatch")
    else:
        path.write_bytes(payload.encode("utf-8"))
    print("2229 material preparation verified", hashlib.sha256(payload.encode()).hexdigest()[:12])
