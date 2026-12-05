"""Test the occupied cargo, two name badges, and an independently selected capture port."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def exchange(state, left, right):
    """One native full exposure; equal occupations do not change."""
    out = np.zeros_like(state)
    for word, vector in enumerate(state):
        if ((word >> left) ^ (word >> right)) & 1:
            out[word ^ (1 << left) ^ (1 << right)] = -1j * vector
        else:
            out[word] = vector
    return out


def move(state, left, right):
    """Crossed inter-block exposures, followed by the local address correction."""
    for i, j in [(left, right + 1), (left + 1, right), (left, left + 1), (right, right + 1)]:
        state = exchange(state, i, j)
    return state


def occupancy_probability(state, port):
    return float(sum(np.vdot(vector, vector).real for word, vector in enumerate(state)
                     if word & (3 << (2 * port))))


def pointer_readout(state, pocket):
    """Two occupation-controlled -iX half-turns, without reading either data rail."""
    record = np.zeros((len(state), 2, state.shape[1]), dtype=complex)
    for word, vector in enumerate(state):
        count = ((word >> pocket) & 1) + ((word >> (pocket + 1)) & 1)
        record[word, count % 2] = (-1j)**count * vector
    return record


def unitary_badge_swap():
    table = []
    for a in (0, 1):
        for b in (0, 1):
            x, y = a, b
            y ^= x
            x ^= y
            y ^= x
            assert (x, y) == (b, a)
            table.append(2 * x + y)
    return table


def run():
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    rng = np.random.default_rng(inputs["seed"])
    worst = 0.0
    cases = 0
    for index in range(inputs["independent_settings"] + 1):
        amplitudes = rng.normal(size=(2, inputs["partner_dimension"]))
        amplitudes = amplitudes + 1j * rng.normal(size=amplitudes.shape)
        amplitudes /= np.linalg.norm(amplitudes)
        source = rng.normal(size=inputs["source_count"])
        address = rng.normal(size=3)
        address /= max(1.0, np.linalg.norm(address))
        offset = rng.uniform(-np.pi, np.pi)  # known reference and final phase combined
        theta = 2 * np.dot(source, address) + offset if index else 0.0
        probabilities = ((1 + np.cos(theta)) / 2, (1 - np.cos(theta)) / 2)
        for swapped in (0, 1):
            for selected in (0, 1):
                hit = 0.0
                for name, weight in enumerate(probabilities):
                    state = np.zeros((64, inputs["partner_dimension"]), dtype=complex)
                    for data in (0, 1):
                        state[1 << (2 * name + data)] = amplitudes[data]
                    if swapped:
                        state = move(state, 0, 2)
                    found_at = name ^ swapped
                    # Check all cargo/partner amplitudes in the named receiver, up to a shared phase.
                    expected = np.zeros_like(state)
                    for data in (0, 1):
                        expected[1 << (2 * found_at + data)] = (-1)**swapped * amplitudes[data]
                    worst = max(worst, np.linalg.norm(expected - state))
                    captured = move(state, 2 * selected, 4)
                    record = pointer_readout(captured, 4)
                    hit += weight * np.linalg.norm(record[:, 1])**2
                    branch = int(found_at == selected)
                    final_port = 2 if branch else found_at
                    sign = (-1)**(branch + swapped) * (-1j)**branch
                    expected = np.zeros_like(captured)
                    for data in (0, 1):
                        expected[1 << (2 * final_port + data)] = sign * amplitudes[data]
                    worst = max(worst, np.linalg.norm(record[:, branch] - expected),
                                np.linalg.norm(record[:, 1 - branch]),
                                abs(occupancy_probability(captured, 2) - branch))
                worst = max(worst, abs(hit - probabilities[selected ^ swapped]))
                cases += 1
    assert worst < 1e-12
    numerator = inputs["noise_flip_numerator"]
    denominator = inputs["noise_flip_denominator"]
    return {"round": 2721, "receipt_contact_comparisons": cases,
            "branch_partner_tests": 2 * cases, "all_errors_below_1e-12": True,
            "logical_name_permutation": unitary_badge_swap(),
            "neutral_contact_at_port_zero_without_and_with_move": [1, 0],
            "unregistered_dock_worst_case_error_at_neutral": "1/2",
            "symmetric_detector_flip_example": f"{numerator}/{denominator}",
            "noisy_minimax_lower_exact": f"{denominator - 2 * numerator}/{2 * denominator}"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    out = HERE / "results.json"
    result = run()
    if parser.parse_args().check:
        assert json.loads(out.read_text(encoding="utf8")) == result
    else:
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("2721 verified", hashlib.sha256(out.read_bytes()).hexdigest()[:12])
