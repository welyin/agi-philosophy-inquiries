"""Cut calorimetry, coherent exchange on three stations, and one-stop sampling."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))


def ring_state(angle, direction):
    # One excitation per disjoint link. Order the named physical slots a0,b0,a1,b1,a2,b2.
    state = np.zeros((2,) * 6, dtype=complex)
    for choices in itertools.product(range(2), repeat=3):
        slots = [0] * 6
        amplitude = 1
        for v, transferred in enumerate(choices):
            neighbor = (v + direction) % 3
            if transferred:
                slots[2 * neighbor + 1] = 1
                amplitude *= -1j * math.sin(angle)
            else:
                slots[2 * v] = 1
                amplitude *= math.cos(angle)
        state[tuple(slots)] = amplitude
    assert np.isclose(np.vdot(state, state), 1)
    return state


def local_state(state, v):
    axes = [2 * v, 2 * v + 1]
    rest = [i for i in range(6) if i not in axes]
    factor = state.transpose(axes + rest).reshape(4, -1)
    return factor @ factor.conj().T


def graph_and_energy():
    edges = SPEC["oriented_edges"]
    incidence = np.zeros((3, 3))
    for e, (tail, head) in enumerate(edges):
        incidence[tail, e], incidence[head, e] = -1, 1
    w = np.array(SPEC["weights"])
    chord = np.eye(3)[SPEC["chord"]]
    assert np.linalg.matrix_rank(incidence) == 2
    assert np.linalg.matrix_rank(np.vstack([incidence, w])) == 3
    assert np.allclose(w, incidence[0] + 2 * chord)
    for angle in np.linspace(0, math.pi / 2, 21):
        right, left = ring_state(angle, 1), ring_state(angle, -1)
        for v in range(3):
            right_local = local_state(right, v)
            assert np.allclose(right_local, local_state(left, v))
            assert np.isclose(np.trace(right_local @ np.diag([0, 1, 1, 2])), 1)
            assert np.isclose(np.trace(right_local @ np.diag([0, 1, 0, 1])), math.sin(angle)**2)
    err_b, err_m = SPEC["stock_error"], SPEC["chord_error"]
    # Two feasible flows give the same reported zero ledger and saturate its minimax radius.
    h = np.array([err_m - err_b, 0, err_m])
    assert np.isclose(incidence[0] @ h, err_b) and np.isclose(chord @ h, err_m)
    radius = float(w @ h)
    assert np.isclose(radius, err_b + 2 * err_m)
    return {"complete_cycle_both_fluxes": [float(w.sum()), float(-w.sum())],
            "whole_site_density_checks": 63, "minimum_chords_for_all_weights": 1,
            "worst_error_stock0_and_chord": round(radius, 8)}


def one_stop():
    # One excitation passes into R by a resonant two-slot rotation. No intermediate reads.
    times = np.linspace(0, 1, SPEC["ticks"] + 1)
    stocks = np.sin(times * math.pi / 2)**2
    weights = 1 - times[1:]
    coefficients = np.r_[-weights[0], weights[:-1] - weights[1:], weights[-1]]
    exact = float(weights @ np.diff(stocks))
    assert np.isclose(exact, coefficients @ stocks)
    magnitude = np.abs(coefficients).sum() / 2
    rng = np.random.default_rng(SPEC["seed"])
    tick = rng.choice(len(times), SPEC["trials"], p=np.abs(coefficients) / (2*magnitude))
    reading = (rng.random(len(tick)) < stocks[tick]).astype(int)
    estimator = magnitude * np.sign(coefficients[tick]) * (2*reading - 1)
    value = float(estimator.mean() + coefficients.sum() / 2)
    error = magnitude * math.sqrt(2*math.log(2/SPEC["alpha"]) / len(tick))
    assert abs(value - exact) < error
    return {"actual_weighted_transfer": round(exact, 8), "estimate": round(value, 8),
            "two_sided_99pct_margin": round(error, 8), "data_slot_reads_per_trial": 1,
            "coefficient_half_variation": round(float(magnitude), 8)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = {"round": 2736, "triangle": graph_and_energy(), "time_sampling": one_stop()}
    raw = (json.dumps(result, indent=2) + "\n").encode()
    dest = HERE / "results.json"
    if args.check:
        assert raw == dest.read_bytes()
    else:
        dest.write_bytes(raw)
    print("2736 verified", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
