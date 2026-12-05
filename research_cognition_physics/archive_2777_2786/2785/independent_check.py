"""Independently clip the matter edges against all three spacetime faces."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def boost(z, beta):
    # Both events and momenta are stored with components of matching units.
    factor = math.sqrt((1 - beta) / (1 + beta))
    plus = factor * (z[0] + z[1])
    minus = (z[0] - z[1]) / factor
    return np.array([(plus + minus) / 2, (plus - minus) / 2])


def edges(c, length, spec, settings, trial):
    e0 = spec["body_mass"] * c**2 + spec["clock_omega"] * spec["incoming_action"]
    p0 = spec["incoming_momentum"]
    energy = math.hypot(e0, c * p0) + trial["packet_energy"]
    q = trial["direction"] * trial["packet_energy"] / c
    p = p0 + q
    d_rest = spec["receiver_rest_energy"]
    source_energy = spec["emitter_rest_energy"] - trial["packet_energy"]
    flight = length / (c**2 * p / energy)
    lifetime = settings["after_time"] + 3
    sep = settings["source_distance_from_first_port"]
    def worldline(name, t0, x0, t1, e, k):
        speed = c**2 * k / e
        return (name, np.array([e / c, k]), np.array([c*t0, x0]),
                np.array([c*t1, x0 + speed * (t1 - t0)]))
    return [
        worldline("cargo", 0, 0, flight, energy, p),
        worldline("target", -1, length, flight, d_rest, 0),
        worldline("fused", flight, length, lifetime, d_rest + energy, p),
        worldline("emitter", -sep/c, -trial["direction"]*sep, lifetime, source_energy, -q)
    ], flight


def clip(edge_list, c, settings, beta, limit, wrong_caps=False):
    # Rest-frame faces are t=0, t=limit, x=b+wt. Inside means positive.
    # Transport covectors by evaluating them on the inverse-boosted event.
    def faces(z):
        original = boost(z, -beta) if beta else z
        t = original[0] / c
        cap_time = z[0]/c if wrong_caps else t
        return np.array([cap_time, limit - cap_time, original[1] -
                         settings["boundary_initial_position"] - settings["boundary_velocity"] * t])
    hits = {face: [] for face in ("initial", "final", "side")}
    for name, charge, start, end in edge_list:
        first, last = boost(start, beta), boost(end, beta)
        a, b = faces(first), faces(last)
        for j, label in enumerate(hits):
            if abs(b[j] - a[j]) < 1e-13:
                continue
            fraction = -a[j] / (b[j] - a[j])
            if not 0 <= fraction <= 1:
                continue
            point = first + fraction * (last - first)
            if min(np.delete(faces(point), j)) <= 1e-10:
                continue  # outside this face; the test cases avoid its corners
            sign = 1 if b[j] > a[j] else -1
            flux = sign * boost(charge, beta)
            hits[label].append((name, sign, point[0]/c, flux))
    for values in hits.values():
        values.sort(key=lambda h: h[2])
    return hits


def enmom(vector, c):
    return [round(c * vector[0], 9), round(vector[1], 9)]


def total(events):
    return sum((row[3] for row in events), np.zeros(2))


def run():
    settings = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    spec = json.loads((HERE.parent / "2781" / "inputs.json").read_text(encoding="utf-8"))
    anchors = json.loads((HERE.parent / "2777" / "inputs.json").read_text(encoding="utf-8"))
    length = math.dist(*anchors["relation_docks"])
    c, limit = spec["null_speed"], settings["after_time"]
    beta = settings["observer_velocity"] / c
    rows = []
    for trial in spec["trials"]:
        traffic, contact = edges(c, length, spec, settings, trial)
        a = clip(traffic, c, settings, 0, limit)
        b = clip(traffic, c, settings, beta, limit)
        for book in (a, b):
            assert [(h[0], h[1]) for h in book["side"]] == [("cargo", 1), ("fused", -1)]
            assert [h[0] for h in book["initial"]] == ["target"] and not book["final"]
            assert np.linalg.norm(sum((total(v) for v in book.values()), np.zeros(2))) < 1e-10
        assert 0 < a["side"][0][2] < contact < a["side"][1][2] < limit
        assert np.allclose(total(b["side"]), boost(total(a["side"]), beta))
        assert enmom(total(a["side"]), c) == [-60., 0.]
        assert enmom(total(b["side"]), c) == [-75., 11.25]
        rows.append({
            "trial": trial["name"],
            "lab_side_times": [round(h[2], 9) for h in a["side"]],
            "lab_fusion_time": round(contact, 9),
            "boosted_side_times": [round(h[2], 9) for h in b["side"]],
            "boosted_entry": enmom(b["side"][0][3], c), "boosted_exit": enmom(b["side"][1][3], c)
        })
    first, _ = edges(c, length, spec, settings, spec["trials"][0])
    cropped = 2.25
    right = clip(first, c, settings, beta, cropped)
    wrong = clip(first, c, settings, beta, cropped, wrong_caps=True)
    assert [z[0] for z in right["side"]] == ["cargo", "fused"]
    assert [z[0] for z in wrong["side"]] == ["cargo"]
    assert [z[0] for z in wrong["final"]] == ["fused"] and not right["final"]
    return {
        "round": 2785, "method": "clip straight edges against three transported oriented faces",
        "trials": rows, "T_cut_for_slice_test": cropped,
        "correct_transported_cap_side_sum": enmom(total(right["side"]), c),
        "untransported_cap_side_sum": enmom(total(wrong["side"]), c),
        "object_on_untransported_final_cap": "fused"
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run()
    path = HERE / "independent_results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != data:
            raise SystemExit("2785 independent table differs")
    else:
        path.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
    print("2785 all spacetime faces and the wrong-slice counterexample checked")
