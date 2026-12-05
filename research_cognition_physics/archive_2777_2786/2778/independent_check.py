"""Audit the two-port code with an exhaustive adaptive voting tree and rail amplitudes."""
import argparse
import cmath
import json
import math
from pathlib import Path

import numpy as np


def majority_risk(depth, max_error, history=()):
    """Worst possible conditional error, maximizing at each node of the tree."""
    if depth == 0:
        return float(sum(history) > len(history) // 2)
    correct = majority_risk(depth - 1, max_error, history + (0,))
    wrong = majority_risk(depth - 1, max_error, history + (1,))
    return max(correct, (1 - max_error) * correct + max_error * wrong)


def full_exchange(i, j):
    # In the one-excitation sector, a resonant swap multiplies each transfer by -i.
    operator = np.eye(4, dtype=complex)
    operator[i, i] = operator[j, j] = 0
    operator[i, j] = operator[j, i] = -1j
    return operator


def run():
    here = Path(__file__).resolve().parent
    task = json.loads((here / "inputs.json").read_text(encoding="utf-8"))
    fixture = json.loads((here / task["fixture"]).read_text(encoding="utf-8"))
    a, b = [dock[task["response_axis"]] for dock in fixture["relation_docks"]]
    alpha = -math.pi / 2 - a - b
    # Direct two-arm amplitudes with a coherent recombiner.
    p = [abs((1 + cmath.exp(1j * (2 * s + alpha))) / 2) ** 2 for s in (a, b)]
    ideal_error = max(1 - p[0], p[1])
    n = task["replays"]
    risk = majority_risk(n, ideal_error + task["probability_tolerance"])
    independent_risk = majority_risk(n, ideal_error)
    assert independent_risk < risk < 0.000006308
    assert ideal_error > 4000 * risk

    # Sender in indices 0,1 and initially empty destination in 2,3.
    single_slot = full_exchange(2, 3) @ full_exchange(1, 2) @ full_exchange(0, 3)
    assert np.allclose(single_slot[:2, :2], 0)
    transfer = single_slot[2:, :2]
    assert np.array_equal(transfer, -np.eye(2))
    hops = [route[-1] for route in fixture["one_way_exchange_counts"]]
    turn = fixture["turnaround_slots"]
    reply_slots = [int(2 * length + turn) for length in hops]
    half_echo = [(value - turn) * fixture["clock_slot"] / 2 for value in reply_slots]
    gap = abs(half_echo[0] - half_echo[1]) - 2 * task["echo_radius"]
    assert gap > 0.233
    # Checking a channel on all matrix units also tests coherences with a partner.
    for count in hops:
        hop_chain = np.linalg.matrix_power(transfer, count)
        for row in range(2):
            for col in range(2):
                unit = np.zeros((2, 2), dtype=complex)
                unit[row, col] = 1
                assert np.array_equal(hop_chain @ unit @ hop_chain.conj().T, unit)
    # In each public dispatch branch, an occupied slot has parity one for both words.
    parity = np.diag([0, 1, 1, 0])
    assert np.array_equal(parity[1:3, 1:3], np.eye(2)) and parity[0, 0] == 0
    return {
        "vote_A_probabilities": [round(value, 12) for value in p],
        "largest_ideal_majority_error": round(independent_risk, 12),
        "largest_adaptive_majority_error": round(risk, 12),
        "shared_draw_error_with_exact_marginals": round(ideal_error, 12),
        "all_matrix_units_restored_at_both_docks": True,
        "raw_reply_slots": reply_slots,
        "separation_of_closed_echo_windows": round(gap, 12),
        "correct_wiring_score_lower": round(1 - risk, 12),
        "swapped_wiring_score_upper": round(risk, 12),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    path = Path(__file__).with_name("independent_results.json")
    if args.write:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.check and json.loads(path.read_text(encoding="utf-8")) != result:
        raise SystemExit("independent results differ")
    print(json.dumps(result, indent=2))
