"""Two successive contacts of one unreset cargo, with independent or shared shutters."""
import hashlib
import json
import runpy
import sys
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parent
old = runpy.run_path(str(FOLDER.parent / "2700" / "check.py"))
S, T = old["SINGLET"], old["TRIPLET"]
I, AXES = old["I"], old["AXES"]
LIVE = 0.57


def anchor_weights(units):
    anchors = ("A0", "A1", "A2", "A3")
    controls = []
    for station in range(4):
        controls.append([old["scalar"](old["receipt_map"](v, station)) for v in (S, T)])

    def train(who, station):
        address = np.kron(units[who], units[anchors[station]]) @ S
        raw = old["scalar"](old["receipt_map"](address, station))
        a, b = controls[station]
        return np.sqrt(np.clip((raw - b) / (a - b), 0, 1))

    gram = np.eye(4)
    for i, source in enumerate(anchors):
        for j in range(i):
            gram[i, j] = gram[j, i] = train(source, j)
    newcomer = np.array([train("N+", j) for j in range(4)])
    distant = np.array([train("D", j) for j in range(4)])
    return newcomer[2] ** 2, (newcomer @ np.linalg.solve(gram, distant)) ** 2


def slots(address, station):
    live = (0.83 - 0.05 * station, 0.71 + 0.07 * station)
    alternate = 0.11 + 0.08 * station
    mass = np.zeros(2)
    for axis in AXES:
        for sign in (1, -1):
            effects = [(I + sign * axis) / 2, (I - sign * axis) / 2]
            for a in (0, 1):
                for b in (0, 1):
                    reached = alternate if a == b else 1 - alternate
                    born = np.vdot(address, np.kron(effects[a], effects[b]) @ address).real
                    mass[a] += born * reached * live[a] / (6 * 16)
    return mass


def exchange(second_qubit, angle):
    perm = []
    for basis in range(8):
        bits = list(f"{basis:03b}")
        bits[0], bits[second_qubit] = bits[second_qubit], bits[0]
        perm.append(int("".join(bits), 2))
    return np.cos(angle) * np.eye(8) + 1j * np.sin(angle) * np.eye(8)[perm]


def choi(iso):
    state = iso.flatten(order="F") / np.sqrt(8)
    return np.outer(state, state.conj())


def create_routes():
    identity, zero = np.eye(8), np.zeros((8, 8))
    # The single tagged N sector starts at A; the other position is vacant.
    origin = np.vstack((identity, zero))
    transfer = np.block([[zero, identity], [identity, zero]])
    routes = {}
    for a in (0, 1):
        first = np.block([[exchange(1, 0.4 + 0.32 * a), zero], [zero, identity]])
        for d in (0, 1):
            last = np.block([[identity, zero], [zero, exchange(2, 0.56 + 0.27 * d)]])
            actual = last @ transfer @ first @ origin
            assert np.linalg.norm(actual[:8]) < 1e-13
            assert np.linalg.norm(actual.conj().T @ actual - identity) < 1e-13
            routes[a, d] = (choi(first @ origin), choi(actual), choi(last @ transfer @ origin))
    return routes


def joint(first, last, joint_live, routes):
    m, n = slots(first, 0), slots(last, 1)
    return np.array([[joint_live * m[a] * n[d] * routes[a, d][1]
                      for d in (0, 1)] for a in (0, 1)])


def run():
    units = old["make_source_table"]()
    wa, wd = anchor_weights(units)
    routes = create_routes()
    calibration = []
    for joint_live in (LIVE ** 2, LIVE):
        calibration.append([[joint(i, j, joint_live, routes) for j in (T, S)] for i in (T, S)])
    # Prediction is committed before using either actual address together on the serial route.
    forecasts = []
    for table in calibration:
        forecast = sum(pi * pj * table[i][j] for i, pi in enumerate((1 - wa, wa))
                       for j, pj in enumerate((1 - wd, wd)))
        forecasts.append(forecast)
    addresses = [np.kron(units["N+"], units[target]) @ S for target in ("A2", "D")]
    m, n = slots(addresses[0], 0), slots(addresses[1], 1)
    first_receipts = [LIVE * m[a] * routes[a, 0][0] for a in (0, 1)]
    first_prob = sum(np.trace(block).real for block in first_receipts)
    results = {}
    errors = []
    for law, joint_live, forecast in zip(("fresh", "shared"), (LIVE ** 2, LIVE), forecasts):
        opened = joint(*addresses, joint_live, routes)
        errors.append(max(np.linalg.norm((opened - forecast)[a, d]) for a in (0, 1) for d in (0, 1)))
        probability = np.trace(opened.sum(axis=(0, 1))).real
        missed_first_pulse = sum(joint_live * m[a] * n[d] * routes[a, d][2]
                                 for a in (0, 1) for d in (0, 1))
        # The maps are phase sensitive through the entangled reference; probabilities alone miss this.
        poststate_gap = np.linalg.norm((opened.sum(axis=(0, 1)) - missed_first_pulse) / probability, ord="nuc") / 2
        assert poststate_gap > 0.2
        results[law] = {"both": round(float(probability), 13),
                        "D_given_A": round(float(probability / first_prob), 13),
                        "omitted_first_pulse_normalized_choi_trace_distance": round(float(poststate_gap), 12)}
    assert max(errors) < 1e-13
    assert abs(results["shared"]["both"] * LIVE - results["fresh"]["both"]) < 1e-12
    assert len({row["D_given_A"] for row in results.values()}) == 2
    return {"round": 2701, "weights_from_four_anchors": np.round([wa, wd], 12).tolist(),
            "one_time_live_probability_both_models": LIVE,
            "A_receipt": round(float(first_prob), 13),
            "single_station_D_receipt": round(float(LIVE * n.sum()), 13),
            "two_time": results, "independent_address_controls": 4,
            "retained_slot_pair_records": 4, "cargo_and_station_input_dimension": 8,
            "old_reference_dimension": 8, "single_tag_position_outputs": 2,
            "maximum_slot_instrument_frobenius_error_13dp": round(float(max(errors)), 13)}


if __name__ == "__main__":
    result = run()
    out = FOLDER / "results.json"
    if "--check" in sys.argv:
        assert result == json.loads(out.read_text(encoding="utf-8"))
    else:
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("2701 PASS", hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
