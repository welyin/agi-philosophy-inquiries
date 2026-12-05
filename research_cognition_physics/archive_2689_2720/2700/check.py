"""Predict a withheld receipt from real-address comparisons on other pairs."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0])
AXES = (X, Y, Z)
SINGLET = np.array([0, 1, -1, 0]) / np.sqrt(2)
TRIPLET = np.array([0, 1, 1, 0]) / np.sqrt(2)


def gate(axis, angle):
    vector = np.array(axis) / np.linalg.norm(axis)
    return np.cos(angle) * I + 1j * np.sin(angle) * sum(x * a for x, a in zip(vector, AXES))


def detectors(station):
    """Maps on both local payloads after a joint occupation pulses the given slot."""
    swapping = np.eye(4)[[0, 2, 1, 3]]
    maps = []
    for slot in (0, 1):
        angle = 0.22 + 0.04 * station + 0.31 * slot
        maps.append(np.cos(angle) * np.eye(4) + 1j * np.sin(angle) * swapping)
    return maps


def receipt_map(address, station):
    # Random common rotations need only send the final readout axis to ±X,±Y,±Z.
    # All other hardware here sees the addresses solely through those two readouts.
    contacts = np.zeros(2)
    alternate = 0.06 + 0.032 * station
    live = (0.93 - 0.023 * station, 0.80 + 0.012 * station)
    for axis in AXES:
        for sign in (1, -1):
            effects = ((I + sign * axis) / 2, (I - sign * axis) / 2)
            for left in (0, 1):
                for right in (0, 1):
                    mass = np.vdot(address, np.kron(effects[left], effects[right]) @ address).real
                    # The second router flips its bit except on its registered alternate branch.
                    same_slot = alternate if left == right else (1 - alternate)
                    contacts[left] += mass * same_slot * live[left] / (16 * 6)
    # Unnormalized Choi output keeps both untouched old partners on two successful inputs.
    maps = detectors(station)
    choi = np.zeros((16, 16), dtype=complex)
    for prob, unitary in zip(contacts, maps):
        vec = unitary.flatten(order="F") / 2
        choi += prob * np.outer(vec, vec.conj())
    return choi


def scalar(instrument):
    return float(np.trace(instrument).real)


def make_source_table():
    return {
        "A0": I, "A1": gate([1, 0, 0], 0.31),
        "A2": gate([0, 1, 0], 0.34), "A3": gate([0, 0, 1], 0.36),
        "D": gate([0.43, -0.35, 0.81], 0.37),
        "N+": gate([0.29, 0.52, 0.73], 0.38),
        "N-": gate([0.29, 0.52, -0.73], 0.38),
    }


def experiment():
    units = make_source_table()
    stations = {key: i for i, key in enumerate(("A0", "A1", "A2", "A3", "D"))}
    anchors = list(stations)[:-1]
    pair_log = []
    station_controls = {key: (receipt_map(SINGLET, i), receipt_map(TRIPLET, i))
                        for key, i in stations.items()}

    def run(first, second):
        pair_log.append((first, second))
        address = np.kron(units[first], units[second]) @ SINGLET
        return receipt_map(address, stations[second])

    def trained_overlap(first, second):
        signal, background = map(scalar, station_controls[second])
        fraction = (scalar(run(first, second)) - background) / (signal - background)
        assert -1e-10 <= fraction <= 1 + 1e-10
        return float(np.sqrt(np.clip(fraction, 0, 1)))

    gram = np.identity(len(anchors))
    for i, first in enumerate(anchors):
        for j, second in enumerate(anchors[:i]):
            gram[i, j] = gram[j, i] = trained_overlap(first, second)
    d = np.array([trained_overlap("D", station) for station in anchors])
    new_data = {name: np.array([trained_overlap(name, station) for station in anchors])
                for name in ("N+", "N-")}
    assert not any({i, j} in ({"N+", "D"}, {"N-", "D"}) for i, j in pair_log)
    training_count = len(pair_log)
    a, b = map(scalar, station_controls["D"])
    fold = {}
    for name, row in new_data.items():
        signed = row @ np.linalg.solve(gram, d)
        fit_residual = max(abs(row @ np.linalg.solve(gram, row) - 1),
                           abs(d @ np.linalg.solve(gram, d) - 1))
        assert fit_residual < 1e-11
        probability = b + (a - b) * signed ** 2
        predicted_map = signed ** 2 * station_controls["D"][0] + (1 - signed ** 2) * station_controls["D"][1]
        fold[name] = (probability, predicted_map, fit_residual)

    g3 = gram[:3, :3]
    r, y = new_data["N+"][:3], d[:3]
    center = r @ np.linalg.solve(g3, y)
    radius = np.sqrt((1 - r @ np.linalg.solve(g3, r)) * (1 - y @ np.linalg.solve(g3, y)))
    three_choices = sorted(b + (a - b) * c ** 2 for c in (center - radius, center + radius))
    first3_difference = np.max(np.abs(new_data["N+"][:3] - new_data["N-"][:3]))
    assert first3_difference < 1e-12
    outcomes = {}
    map_errors = []
    for name, (prediction, predicted_map, residual) in fold.items():
        observed = run(name, "D")
        delta = np.linalg.norm(observed - predicted_map, ord="nuc")
        map_errors.append(delta)
        assert delta < 1e-12 and abs(scalar(observed) - prediction) < 1e-12
        outcomes[name] = {"predicted": round(prediction, 12), "withheld": round(scalar(observed), 12)}
    assert np.allclose(three_choices, sorted(row["withheld"] for row in outcomes.values()),
                       rtol=0, atol=1e-11)
    assert np.ptp(three_choices) > 0.001
    # Different station contrasts; replacing D's controls by A0's must be detectable.
    a0, b0 = map(scalar, station_controls["A0"])
    ratio = (fold["N+"][0] - b) / (a - b)
    wrong_station = abs(b0 + (a0 - b0) * ratio - fold["N+"][0])
    assert wrong_station > 0.0001
    q0_overlaps = [d[0], *[v[0] for v in new_data.values()], *gram[0, 1:]]
    assert min(q0_overlaps) > np.sqrt(0.5)
    return {
        "round": 2700, "pair_training_calls_for_two_candidates": training_count,
        "withheld_pairs_seen_before_prediction": 0,
        "smallest_q0_calibrated_square": round(min(q0_overlaps) ** 2, 12),
        "anchor_gram_eigenvalues": np.linalg.eigvalsh(gram).round(12).tolist(),
        "D_controls_singlet_triplet": [round(a, 12), round(b, 12)],
        "four_anchor_holdouts": outcomes,
        "three_anchor_all_possible_receipts": np.round(three_choices, 12).tolist(),
        "three_anchor_distinct_receipt_gap": round(float(np.ptp(three_choices)), 12),
        "three_anchor_training_difference": round(float(first3_difference), 12),
        "whole_contact_map_choi_trace_error_12dp": round(float(max(map_errors)), 12),
        "wrong_station_control_misprediction": round(float(wrong_station), 12),
    }


if __name__ == "__main__":
    result = experiment()
    saved = Path(__file__).with_name("results.json")
    if "--check" in sys.argv:
        assert result == json.loads(saved.read_text(encoding="utf-8"))
    else:
        saved.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    signature = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12]
    print("2700 PASS", signature)
