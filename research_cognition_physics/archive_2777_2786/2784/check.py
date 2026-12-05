"""Material relay times and full instrument of the two-station phase gate."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def slot(index):
    return tuple((index >> k) & 1 for k in (3, 2, 1, 0))


def gate(permutation, phase):
    matrix = np.zeros((16, 16))
    for j in range(16):
        bits = slot(j)
        out = permutation(*bits)
        k = sum(bit << shift for bit, shift in zip(out, (3, 2, 1, 0)))
        matrix[k, j] = phase(*bits)
    return matrix


def gates_and_instrument():
    # The order is (cargo A, cargo B, degenerate source a, degenerate source b).
    same = lambda i, j, a, b: (i, j, a, b)
    unit_phase = lambda i, j, a, b: 1
    copy = gate(lambda i, j, a, b: (i, j, a ^ i, b), unit_phase)
    flip = gate(lambda i, j, a, b: (i, j, a, b ^ 1), unit_phase)
    phase = gate(same, lambda i, j, a, b: (-1) ** (j * b))
    correct = gate(same, lambda i, j, a, b: (-1) ** i)
    h = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
    to_read = np.kron(np.eye(8), h)
    # Unit gap represents any common calibrated positive gap. Additive
    # constants and the two individual energy operators commute separately.
    generators = [np.diag([slot(k)[site] for k in range(16)]) for site in (0, 1)]
    for oper in (copy, flip, phase, correct, to_read):
        for energy in generators:
            assert np.max(abs(oper @ energy - energy @ oper)) < 1e-12
    bell = np.array([1., 0., 0., 1.])[:, None] / np.sqrt(2)
    start = np.kron(np.eye(4), bell)
    late, early = [], []
    for r in range(2):
        measure_a = np.diag([slot(k)[2] == r for k in range(16)])
        halfway = to_read @ phase @ (flip if r else np.eye(16)) @ measure_a @ copy @ start
        for s in range(2):
            rows = [index for index in range(16) if slot(index)[2:] == (r, s)]
            early.append(halfway[rows, :])
            late.append(((correct if s else np.eye(16)) @ halfway)[rows, :])
    return early, late


def choi(operators):
    vectors = [k.reshape(-1, order="F") / 2 for k in operators]
    return sum(np.outer(v, v.conj()) for v in vectors)


def run():
    params = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    old_bytes = (HERE.parent / "2777" / "inputs.json").read_bytes()
    old = json.loads(old_bytes)
    index = params["relay_index_zero_based"]
    links = [row[index] for row in old["one_way_exchange_counts"]]
    hop = sum(links) + params["relay_turn_slots"]
    t = old["clock_slot"]
    b_done = (params["sender_gates_slots"] + hop + params["receiver_gates_slots"]) * t
    ack_arrives = b_done + hop * t
    end = ack_arrives + params["sender_correction_slots"] * t
    assert b_done < params["early_deadline"] < ack_arrives <= end < params["late_deadline"]

    early, late = gates_and_instrument()
    cz = np.diag([1., 1., 1., -1.])
    za = np.diag([1., 1., -1., -1.])
    for n, (before, after) in enumerate(zip(early, late)):
        assert np.max(abs(after - cz / 2)) < 1e-12
        expected = (za if n % 2 else np.eye(4)) @ cz / 2
        assert np.max(abs(before - expected)) < 1e-12
    assert np.max(abs(sum(k.T @ k for k in late) - np.eye(4))) < 1e-12
    assert np.max(abs(choi(late) - choi([cz]))) < 1e-12
    early_choi_distance = np.abs(np.linalg.eigvalsh(choi(early) - choi([cz]))).sum() / 2
    assert abs(early_choi_distance - .5) < 1e-12
    # An energy-conserving witness puts each station's two rails A/R or B/S
    # in the one-excitation eigenspace. Here we use the local logical bases
    # |0,1> and |1,0>, retaining both reference registers.
    plus_plus = np.full(4, .5)
    pure = cz @ plus_plus
    coeffs = np.linalg.svd(pure.reshape((2, 2)), compute_uv=False)
    assert np.allclose(coeffs**2, [.5, .5])
    early_state = sum(np.outer(k @ plus_plus, k @ plus_plus) for k in early)
    assert abs(float(pure @ early_state @ pure) - .5) < 1e-12
    return {
        "round": 2784, "2777_inputs_sha256": hashlib.sha256(old_bytes).hexdigest(),
        "one_way_segments_slots": links, "one_way_with_relay_slots": hop,
        "receiver_fired_at": round(b_done, 9), "return_arrives_at": round(ack_arrives, 9),
        "full_gate_at": round(end, 9), "outcome_probabilities": [.25] * 4,
        "early_choi_trace_distance": .5, "early_half_diamond_distance": .5,
        "late_half_diamond_distance": 0, "late_output_schmidt_weights": [.5, .5],
        "shared_source_spent": params["source_bell_pairs"],
        "late_distinct_result_bits": 2, "message_trips": 2
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run()
    path = HERE / "results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != data:
            raise SystemExit("2784 result mismatch")
    else:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("2784 material relay and full four-branch instrument checked")
