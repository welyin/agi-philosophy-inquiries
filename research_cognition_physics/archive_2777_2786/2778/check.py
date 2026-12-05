"""Two-setting closed-loop dispatch. Run with --write only to refresh results."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def wrong_majority(n, wrong_bit_probability):
    return sum(
        math.comb(n, k) * wrong_bit_probability ** k * (1 - wrong_bit_probability) ** (n - k)
        for k in range(n // 2 + 1, n + 1)
    )


def ship_bell(hops):
    # The axes track occupied station, cargo rail and inaccessible partner.
    # An empty destination and two crossed full exchanges give -i X on the cargo;
    # the local full exchange gives -i X again. Neither touches the partner.
    state = np.zeros((hops + 1, 2, 2), dtype=complex)
    origin = np.eye(2) / math.sqrt(2)
    state[0] = origin
    for i in range(hops):
        state[i + 1] = -1j * state[i, ::-1]
        state[i] = 0
        state[i + 1] = -1j * state[i + 1, ::-1]
    assert np.count_nonzero(state[:-1]) == 0
    overlap = abs(np.vdot(origin, state[-1])) ** 2
    assert math.isclose(overlap, 1.0)
    return round(float(overlap), 12)


def evaluate():
    settings = json.loads((HERE / "inputs.json").read_text(encoding="utf-8-sig"))
    fixture = json.loads((HERE / settings["fixture"]).read_text(encoding="utf-8-sig"))
    a, b = [dock[settings["response_axis"]] for dock in fixture["relation_docks"]]
    n = settings["replays"]
    assert a > b and 0 < a - b < math.pi and n % 2 == 1
    phase = -math.pi / 2 - (a + b)
    receipt = [(1 + math.cos(2 * x + phase)) / 2 for x in (a, b)]
    wrong_bit = (1 - math.sin(a - b)) / 2
    worst_wrong_bit = wrong_bit + settings["probability_tolerance"]
    assert 0 <= wrong_bit <= worst_wrong_bit < 0.5
    risk = wrong_majority(n, worst_wrong_bit)
    hops = [route[-1] for route in fixture["one_way_exchange_counts"]]
    tick = fixture["clock_slot"]
    delay = fixture["turnaround_slots"]
    centers = [h * tick for h in hops]
    radius = settings["echo_radius"]
    separation = abs(centers[0] - centers[1])
    assert radius >= fixture["half_echo_tolerance"] and separation > 2 * radius
    bell = [ship_bell(length) for length in hops]
    outcomes = []
    for planted, p in enumerate(receipt):
        # Enumerate complete records rather than sampling only accepted trials.
        good, exchanged = 0.0, 0.0
        for history in itertools.product((0, 1), repeat=n):
            votes = sum(history)
            weight = p ** votes * (1 - p) ** (n - votes)
            proposed = 0 if votes > n // 2 else 1
            for swap in (0, 1):
                dock = proposed ^ swap
                elapsed = (2 * hops[dock] + delay) * tick
                half = (elapsed - delay * tick) / 2
                hit = abs(half - centers[planted]) <= radius
                assert hit == (dock == planted)
                if swap:
                    exchanged += weight * hit * bell[dock]
                else:
                    good += weight * hit * bell[dock]
        assert good >= 1 - risk - 1e-12 and exchanged <= risk + 1e-12
        assert abs(good + exchanged - 1) < 1e-12
        outcomes.append({"correct_wiring": good, "crossed_wiring": exchanged})
    return {
        "receipt_phase": phase, "probability_vote_A": receipt, "nominal_single_error": wrong_bit,
        "certified_error_upper_bound": risk, "min_joint_score": 1 - risk,
        "crossed_wiring_joint_score_ceiling": risk, "joint_scores_by_hidden_setting": outcomes,
        "sixth_corrected_half_echo": centers, "echo_center_separation": separation,
        "sixth_probe_ticks_after_launch": [2 * h + delay for h in hops],
        "one_way_payload_transfer_ticks": hops, "bell_fidelity_each_route": bell,
        "perfectly_correlated_replay_error_at_same_single_receipt_rates": wrong_bit
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    output = HERE / "results.json"
    if args.write:
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        saved = json.loads(output.read_text(encoding="utf-8"))
        assert saved.keys() == result.keys()
        for key, value in result.items():
            if key == "joint_scores_by_hidden_setting":
                for expected, observed in zip(saved[key], value):
                    assert expected.keys() == observed.keys()
                    assert all(math.isclose(expected[k], observed[k], rel_tol=1e-10, abs_tol=1e-13) for k in expected)
            else:
                np.testing.assert_allclose(saved[key], value, rtol=1e-10, atol=1e-13)
    print(json.dumps(result, ensure_ascii=False))
