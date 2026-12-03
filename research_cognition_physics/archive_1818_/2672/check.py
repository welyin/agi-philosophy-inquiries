"""Real two-word exchanges: frequency filtering, alignment and fixed-graph obstructions."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
V, P, Q, R = np.eye(4)


def skew_plane(v, u):
    return np.outer(u, v) - np.outer(v, u)


def generator(rate, angle, secondary):
    u = np.cos(angle) * P + np.sin(angle) * Q
    tangent = -np.sin(angle) * P + np.cos(angle) * Q
    return rate * (skew_plane(V, u) + secondary * skew_plane(tangent, R))


def wave(words, source=V, index=0):
    w = np.zeros((words, len(source)))
    w[index] = source
    return w


def exchange(state, j, k, gen, time):
    # Exponentiate the physical real generator independently of the projected amplitudes.
    z = np.zeros_like(gen)
    h = np.block([[z, gen], [gen, z]]) * time
    assert np.allclose(h.T, -h)
    pieces = max(1, int(np.ceil(np.linalg.norm(h, ord=np.inf))))
    exp = np.eye(len(h))
    term = exp.copy()
    for order in range(1, 25):
        term = term @ (h / (pieces * order))
        exp += term
    pulse = np.linalg.matrix_power(exp, pieces)
    before = state[[j, k]].ravel()
    after = pulse @ before
    assert abs(before @ before - after @ after) < 1.e-12
    state[[j, k]] = after.reshape(2, -1)


def num(x):
    result = round(float(x), 10)
    return result if result else 0.


def angle_check(cfg):
    rates = cfg["rates"]
    secondary = cfg["secondary_to_active_rates"]
    assert all(max(1, nu) < 3 for nu in secondary)
    times = [np.pi / (2 * r) for r in rates]
    path = [generator(w, 0, nu) for w, nu in zip(rates[:3], secondary[:3])]
    rows = []
    for trial in cfg["angle_in_pi"]:
        theta = trial * math.pi
        unknown = generator(rates[3], theta, secondary[3])
        single = wave(2)
        exchange(single, 0, 1, unknown, times[3])
        assert np.linalg.norm(single[0]) < 1.e-12
        same = wave(2)
        exchange(same, 0, 1, path[0], times[0]/2)
        exchange(same, 0, 1, unknown, times[3]/2)
        graph = wave(4)
        for i in range(3):
            exchange(graph, i, i+1, path[i], times[i]*(0.5 if i == 0 else 1.))
        exchange(graph, 0, 3, unknown, 1.5 * times[3])
        projected = (1-math.cos(theta))/2
        assert abs(V @ same[0] - projected) < 1.e-12
        assert abs(V @ graph[0] + projected) < 1.e-12
        assert np.linalg.norm(same[0]) + 1.e-12 >= projected
        assert np.linalg.norm(graph[0]) + 1.e-12 >= projected
        rows.append([num(trial), num(V @ same[0]), num(np.linalg.norm(same[0])),
                     num(V @ graph[0]), num(np.linalg.norm(graph[0]))])
    return {"complete_transfer_times": [num(t) for t in times],
            "columns": ["angle_over_pi", "origin_projection", "origin_norm",
                        "bypass_origin_projection", "bypass_origin_norm"],
            "rows": rows}


def alias_check():
    gen = generator(1, 0, 3)
    seed = (V + Q)/math.sqrt(2)
    w = wave(2, seed)
    exchange(w, 0, 1, gen, math.pi/4)
    exchange(w, 0, 1, gen, math.pi/4)
    assert np.linalg.norm(w[0]) < 1.e-12
    rank = np.linalg.matrix_rank([np.linalg.matrix_power(gen, k) @ seed for k in range(4)])
    assert rank == 4
    partial = wave(2, seed)
    exchange(partial, 0, 1, gen, math.pi/6)
    return {"initial_cyclic_dimension": int(rank), "two_half_origin_norm": num(np.linalg.norm(w[0])),
            "origin_norm_squared_at_one_third": num(partial[0] @ partial[0]),
            "single_rate_prediction_at_one_third": .75}


def graph_countertests(cfg):
    reference = generator(1, 0, 1)
    links = [generator(1, math.pi * frac, 1) for frac in (0, .5, 1/3)]
    gauges = [np.eye(4)]
    for gen in links:
        nxt = -gen @ gauges[-1] @ reference
        assert np.allclose(gen @ gauges[-1], nxt @ reference)
        assert np.allclose(gen @ nxt, gauges[-1] @ reference)
        gauges.append(nxt)
    assert np.linalg.matrix_rank(np.array([V, links[0] @ V, links[1] @ V])) == 3
    # Reinitialize at each word and use the identical fixed schedule.
    for index in range(4):
        w, aligned = wave(4, index=index), wave(4, index=index)
        for step in range(cfg["graph_pulses"]):
            j = [0,1,2,1,0,2,1][step % 7]
            t = (17 * step + 4) % 31 / 8
            exchange(w, j, j+1, links[j], t)
            exchange(aligned, j, j+1, reference, t)
            assert np.allclose(np.linalg.norm(w, axis=1), np.linalg.norm(aligned, axis=1),
                               atol=1.e-12, rtol=0)
    signs = [1, -1, 1, 1]
    w, aligned = wave(4), wave(4)
    edges = [(0,1),(1,2),(2,3),(3,0),(0,2)]
    for step in range(cfg["graph_pulses"]):
        j,k = edges[step % len(edges)]
        t = (13 * step + 3) % 29 / 9
        exchange(w, j, k, signs[j]*signs[k]*reference, t)
        exchange(aligned, j, k, reference, t)
        assert np.allclose(w, np.array(signs)[:,None]*aligned, rtol=0, atol=1.e-12)
    return {"tree_seed_and_two_incident_directions_rank": 3,
            "tree_origins_tested": 4, "tree_word_norms_identical": True,
            "graph_with_cycles_sign_gauge": signs, "word_signs_verified": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument("--write", action="store_true")
    opts.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    data = {"alignment":angle_check(cfg), "alias":alias_check(), "graph":graph_countertests(cfg)}
    out = ROOT / "results.json"
    if args.write:
        with out.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    if json.loads(out.read_text(encoding="utf-8")) != data:
        raise SystemExit("2672 result mismatch")
    print("2672 main",hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == "__main__":
    main()
