"""Two real determinant roots, two selectable color ports, no color correction."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def sign(word):
    return (-1) ** sum(a > b for i, a in enumerate(word) for b in word[i + 1 :])


def antisymmetric_root_flags():
    """Resolve the actual six fundamental leaves by their weak label only."""
    flags = {}
    for word in itertools.permutations(range(6)):
        up = tuple(i for i, item in enumerate(word) if item % 2 == 0)
        down = tuple(i for i in range(6) if i not in up)
        up_color = tuple(word[i] // 2 for i in up)
        down_color = tuple(word[i] // 2 for i in down)
        flags.setdefault(up, []).append(sign(word) * sign(up_color) * sign(down_color))
    assert len(flags) == 20
    assert all(len(v) == 36 and len(set(v)) == 1 for v in flags.values())
    return len(flags)


def pair_code():
    pair = np.zeros((3, 3, 3))
    for i, j, k in itertools.permutations(range(3)):
        pair[i, j, k] = sign((k, i, j)) / np.sqrt(2)
    return pair.reshape(9, 3)


def triple_project(encoding, slots):
    forward = tuple(slots) + tuple(i for i in range(5) if i not in slots) + (5,)
    word = encoding.reshape((3,) * 5 + (27,)).transpose(forward).reshape(27, -1)
    singlet = np.zeros((3, 3, 3))
    for triple in itertools.permutations(range(3)):
        singlet[triple] = sign(triple) / np.sqrt(6)
    vector = singlet.ravel()
    physical = np.outer(vector, vector @ word).reshape((3,) * 5 + (27,))
    restored = physical.transpose(np.argsort(forward)).reshape(243, 27)
    compressed = encoding.T @ restored
    assert np.linalg.norm(encoding @ compressed - restored) < 1e-12
    return compressed


def phase(projection, angle):
    return np.eye(len(projection)) + np.expm1(1j * angle) * projection


def make_results():
    flags = antisymmetric_root_flags()
    pair = pair_code()
    encoder = np.kron(np.eye(3), np.kron(pair, pair))
    first = triple_project(encoder, (0, 1, 2))
    second = triple_project(encoder, (0, 3, 4))
    eye = np.eye(27)
    assert np.allclose(first @ second @ first, first / 9)
    assert np.allclose(second @ first @ second, second / 9)
    assert np.isclose(np.linalg.eigvalsh(first + second)[-1], 4 / 3)
    assert np.linalg.matrix_rank(first, tol=1e-9) == 3

    # Real two-plane calculation determines the two neutral phase pulses.
    beta = np.arccos(31 / 112)
    p = np.diag([1.0, 0.0])
    q = np.array([1 / 3, np.sqrt(8) / 3])
    before = phase(np.outer(q, q), beta) @ phase(p, np.pi) @ q
    gamma = np.angle(before[1]) - np.angle(before[0])
    u = phase(first, gamma) @ phase(second, beta) @ phase(first, np.pi)
    a = 0.75
    no_first = eye + (np.sqrt(1 - a) - 1) * first
    effect1 = a * first
    effect2 = no_first @ u @ second @ u.conj().T @ no_first
    assert np.max(np.abs(effect2 - a * second)) < 1e-12
    assert np.linalg.eigvalsh(eye - effect1 - effect2)[0] > -1e-12

    # In the real dual encoding the normalized post-click Choi state on
    # R,B1,B2 is E^T/tr(E). The Bell projection on R,Bi is precisely Pi.
    def click(effect, bell):
        rate = np.trace(effect).real / 27
        fidelity = np.trace(bell @ effect.T).real / np.trace(effect).real
        return [round(float(rate), 12), round(float(fidelity), 12)]

    naive_second = (eye - first) @ second @ (eye - first)
    ideal = [click(effect1, first), click(effect2, second)]
    naive = [click(first, first), click(naive_second, second)]
    assert np.allclose(ideal, [[1 / 12, 1], [1 / 12, 1]])
    assert np.allclose(naive, [[1 / 9, 1], [8 / 81, 8 / 9]])
    return {
        "weak_address_flags_per_root": flags,
        "fixed_addresses_two_roots_preselection": "1/400",
        "rank_per_sender_projector": 3,
        "maximum_eigenvalue_sum": "4/3",
        "physical_sender_color_dimension_and_encoded_dimension": [243, 27],
        "compensation_cos_beta": "31/112",
        "compensation_gamma_radians": round(float(gamma), 12),
        "optimal_ports_click_and_old_partner_fidelity": ideal,
        "naive_ports_click_and_old_partner_fidelity": naive,
        "optimal_all_ready_click_rate": "1/6",
        "naive_all_ready_click_rate": "17/81",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = json.dumps(make_results(), indent=2, ensure_ascii=False) + "\n"
    output = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert output.read_text(encoding="utf-8") == payload
    else:
        output.write_text(payload, encoding="utf-8")
    print("2577 independent OK", hashlib.sha256(payload.encode()).hexdigest()[:12])
