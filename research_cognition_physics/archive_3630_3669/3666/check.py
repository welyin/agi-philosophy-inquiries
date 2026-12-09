"""Exact finite linear-circuit calculation. Run with --check to compare saved output."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def edge(n, i):
    displacement = np.eye(n)[i] - np.eye(n)[i + 1]
    return np.outer(displacement, displacement)


def propagator(cap, stiffness, t):
    root = np.diag(np.sqrt(cap))
    inv = np.diag(1 / np.sqrt(cap))
    vals, vectors = np.linalg.eigh(inv @ stiffness @ inv)
    freq = np.sqrt(vals)
    cosine = (vectors * np.cos(freq * t)) @ vectors.T
    sine = (vectors * (np.sin(freq * t) / freq)) @ vectors.T
    dsine = -(vectors * (freq * np.sin(freq * t))) @ vectors.T
    return np.block([[inv @ cosine @ root, inv @ sine @ inv],
                     [root @ dsine @ root, root @ cosine @ inv]])


def spectrum(n, longitudinal, parasitic):
    lap = sum((edge(n, i) for i in range(n - 1)), start=np.zeros((n, n)))
    cap = CFG["site_capacitance"] + parasitic * np.diag(lap)
    inv = np.diag(1 / np.sqrt(cap))
    stiff = longitudinal * np.eye(n) + CFG["inverse_inductance_per_closed_seam"] * lap
    vals, eigen = np.linalg.eigh(inv @ stiff @ inv)
    freq = np.sqrt(vals)
    flux = inv @ eigen
    common = np.ones(n) @ flux / math.sqrt(n)
    np.testing.assert_allclose(flux @ flux.T, inv @ inv, atol=1e-13)
    return {"frequencies": freq.tolist(),
            "local_residues": (flux ** 2).tolist(),
            "opposite_end_cross_residue": (flux[0] * flux[-1]).tolist(),
            "normalized_uniform_residue": (common ** 2 / (common @ common)).tolist(),
            "displacement_constrained_collective_capacitance": float(sum(cap)),
            "displacement_constrained_collective_axial_stiffness": n * longitudinal}


def stored(stiff, cov, capacitance):
    n = len(stiff)
    return float((np.trace(stiff @ cov[:n, :n]) +
                  np.trace(cov[n:, n:]) / capacitance) / 2)


def order(first, bell, longitudinal_modes):
    n = 3
    one = np.eye(n)
    cap = CFG["site_capacitance"]
    caps = np.full(n, cap)
    k = CFG["inverse_inductance_per_closed_seam"]
    v = np.array([1, -1, 0]) / math.sqrt(2)
    t = math.pi * CFG["common_clock_delay_in_pi"]
    period = math.pi * CFG["echo_phase_space_period_in_pi"]
    totals = dict.fromkeys(["initial_energy", "switch1_work", "switch2_work",
                            "final_energy", "echo_residual_energy"], 0.)
    read = {}
    for axial, longitudinal in enumerate(longitudinal_modes):
        base = longitudinal * one
        freq = math.sqrt(longitudinal / cap)
        partial = base + k * edge(n, first)
        final = partial + k * edge(n, 1 - first)
        s1 = propagator(caps, partial, t)
        hold = propagator(caps, final, CFG["final_hold"])
        echo = propagator(caps, partial, period - t) @ s1
        for pol in range(CFG["polarizations"]):
            tagged = bell and axial == 0 and pol == 0
            occup = one + (np.outer(v, v) if tagged else 0)
            empty = np.zeros_like(one)
            cov = np.block([[occup / (2 * cap * freq), empty],
                            [empty, occup * cap * freq / 2]])
            interim = s1 @ cov @ s1.T
            post = hold @ interim @ hold.T
            initial = stored(base, cov, cap)
            w1 = k * np.trace(edge(n, first) @ cov[:n, :n]) / 2
            w2 = k * np.trace(edge(n, 1 - first) @ interim[:n, :n]) / 2
            last = stored(final, post, cap)
            np.testing.assert_allclose(last - initial, w1 + w2, atol=1e-12)
            totals["initial_energy"] += initial
            totals["switch1_work"] += float(w1)
            totals["switch2_work"] += float(w2)
            totals["final_energy"] += last
            totals["echo_residual_energy"] += stored(base, echo @ cov @ echo.T, cap) - initial
            if tagged:
                start = np.r_[v / math.sqrt(2 * cap * freq), np.zeros(n)]
                for key, step in [("on_closure", s1), ("after_hold", hold @ s1), ("echo", echo)]:
                    r = step @ start
                    read[key] = {"reference_X_times_local_flux": r[:n].tolist(),
                                 "reference_X_times_local_charge": r[n:].tolist(),
                                 "reference_X_times_prepared_relative_flux": float(v @ r[:n])}
                    assert abs(sum(r[:n])) + abs(sum(r[n:])) < 2e-13
                np.testing.assert_allclose(echo, np.eye(2 * n), atol=2e-13)
    totals["total_control_work"] = totals["switch1_work"] + totals["switch2_work"]
    return {"all_oscillators": totals, "old_partner_readout": read}


def compute():
    sites = CFG["axial_inner_sites"]
    axial = CFG["axial_inverse_inductance"] * (
        2 - 2 * np.cos(np.pi * np.arange(1, sites + 1) / (sites + 1)))
    ideal = {str(n): [spectrum(n, l, 0.) for l in axial] for n in [1, 2, 3]}
    pads = {str(n): spectrum(n, axial[0], CFG["seam_terminal_capacitance_in_competitor"])
            for n in [2, 3]}
    f = np.array(ideal["3"][0]["frequencies"])
    t = CFG["spectroscopy_window"]
    resolution_bound = 2 / (t * min(np.diff(f)))
    schedules = {label: {state: order(first, bell, axial)
                         for state, bell in [("with_partner", True), ("vacuum", False)]}
                 for label, first in [("12_then_23", 0), ("23_then_12", 1)]}
    for i in range(3):
        assert abs(ideal["3"][0]["normalized_uniform_residue"][i] - int(i == 0)) < 1e-12
    lo = pads["3"]["normalized_uniform_residue"][2]
    assert 0 < lo < 0.05
    return {"ideal_network": ideal, "parasitic_network_low_axial_mode": pads,
            "rectangular_complex_demodulation_worst_single_other_line": resolution_bound,
            "schedules": schedules}


def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for val, ref in zip(actual, saved):
            compare(val, ref)
    else:
        assert math.isclose(actual, saved, rel_tol=2e-10, abs_tol=2e-12), (actual, saved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = compute()
    path = HERE / "results.json"
    if args.check:
        compare(data, json.loads(path.read_text(encoding="utf-8")))
        print("3666 main check passed")
    else:
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
