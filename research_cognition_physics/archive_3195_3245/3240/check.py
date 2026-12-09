"""Rebuild the parity witness directly from the archived Harvard Dataverse tables."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def parse(tab):
    payload = tab["raw"].encode("utf-8")
    assert len(payload) == tab["bytes"]
    assert hashlib.sha256(payload).hexdigest() == tab["sha256"]
    rows = csv.DictReader(io.StringIO(tab["raw"]), delimiter="\t")
    return [{key: float(value) for key, value in row.items()} for row in rows]


def triangle_calibration():
    # Integrated Rabi angle is chosen so that bright-vacuum rotation is 2 pi / 3.
    bright = np.array([0.0, 1, 1, 1]) / np.sqrt(3)
    vacuum = np.array([1.0, 0, 0, 0])
    angle = 2 * np.pi / 3
    unitary = (np.eye(4)
               + (np.cos(angle) - 1) * (np.outer(bright, bright) + np.outer(vacuum, vacuum))
               + np.sin(angle) * (np.outer(bright, vacuum) - np.outer(vacuum, bright)))
    readout = unitary.T @ np.diag([1, 1, -1, -1]) @ unitary
    assert np.max(np.abs(np.diag(readout))) < 1e-14
    assert np.allclose(readout @ readout, np.eye(4))
    # Only absolute entries enter the diagonal-null test; vacuum phase is conventional.
    return np.rint(np.abs(readout)).astype(int).tolist()


def parity_audit():
    # Explicit mixed matter state, with both even-with-even and odd-with-odd coherence.
    size = 8
    row, col = np.indices((size, size))
    state_vectors = np.sin((row + 1) * (col + .7)) + 1j * np.cos(row + (col + .3)**2)
    rho = state_vectors @ state_vectors.conj().T
    rho /= np.trace(rho)
    parity = np.diag([(-1)**i.bit_count() for i in range(size)])
    opposite = parity @ rho @ parity
    twirled = (rho + opposite) / 2
    distance = np.abs(np.linalg.eigvalsh(rho - twirled)).sum() / 2
    even = np.diag(parity) > 0
    odd_block_trace_norm = np.linalg.svd(rho[np.ix_(even, ~even)], compute_uv=False).sum()
    values, vectors = np.linalg.eigh(rho - opposite)
    observable = (vectors * np.sign(values)) @ vectors.conj().T
    contrast = np.trace((rho - opposite) @ observable).real
    assert np.isclose(distance, odd_block_trace_norm) and np.isclose(contrast, 4 * distance)
    return {"mixed_state_distance": float(distance), "optimal_contrast": float(contrast)}


def run():
    dat = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    tabs = {name: parse(item) for name, item in dat["public_tables"].items()}
    settings = dat["settings"]
    phases = {r["quenchphase"]: r["Parity"] for r in tabs["FigS7A"]}
    contrast = phases[.5] - phases[-.5]
    odd = contrast / 2
    calibration = max(tabs["Fig3E"], key=lambda r: r["Parity"])
    loops = min(tabs["Fig3F"], key=lambda r: abs(r["Delta/Omega"] - 4))
    series = [loops[f"X{i}"] for i in range(1, 5)]
    embedded = next(r for r in tabs["FigS10B"] if abs(r["Delta/Omega"] - loops["Delta/Omega"]) < 1e-10)
    phase0 = min(((float(d), float(y)) for d, y in dat["original_FigS7B_phi_0"][1:]),
                 key=lambda p: abs(p[0] - loops["Delta/Omega"]))
    assert all(np.isclose(r["Delta/Omega"], s["Delta/Omega"]) and np.isclose(r["X1"], s["X"])
               for r, s in zip(tabs["Fig3F"], tabs["FigS7B"]))
    assert len(tabs["Fig3F"]) == len(tabs["FigS7B"]) == 12
    dx = abs(phase0[0] - loops["Delta/Omega"])
    dy = loops["X1"] - phase0[1]
    misc = settings["illustrative_nonstat_difference_budget"]
    per_mean = settings["illustrative_one_mean_budget"]
    budgets = {}
    for confidence, tail_factor in ((.95, 1), (.99, 2)):
        for systematic in (0., misc):
            width = contrast - systematic
            n = math.floor(4 * math.log(tail_factor / (1 - confidence)) / width**2) + 1
            budgets[f"confidence_{confidence}_tail_{tail_factor}_systematic_{systematic}"] = n
    return {
        "observed_reported_means": {"phase_column_plus_half": phases[.5],
                                     "phase_column_minus_half": phases[-.5],
                                     "difference": contrast, "half_contrast": odd,
                                     "even_component": (phases[.5] + phases[-.5]) / 2},
        "number_block_distance_or_parity_block_if_pi_separated": {
            "exact_means_covariant_instrument": contrast / 4,
            "illustrative_mean_and_instrument_budgets": (contrast - 2 * per_mean - misc) / 4,
            "one_sided_95_and_two_sided_99_design_repetitions_per_setting": budgets},
        "calibration": {"ideal_rectangular_ns": 2000 / (3 * math.sqrt(3) * settings["rabi_quench_mhz"]),
                        "highest_published_time_row": calibration,
                        "ideal_triangle_readout_absolute_entries": triangle_calibration()},
        "retrospective_loop_readings": {"detuning": loops["Delta/Omega"], "X1_to_X4": series,
            "same_embedded_neighbors_connected_X2": embedded["GX2"],
            "same_embedded_neighbors_connected_X3": embedded["GX3"],
            "global_marginal_substitution_X2_minus_X1_squared": series[1] - series[0]**2,
            "above_illustrative_total_loop_budgets": {
                str(b): [i + 1 for i, m in enumerate(series) if m > b]
                for b in settings["candidate_per_loop_budgets"]}},
        "distinct_detuning_comparison": {"pi_over_two_row": [loops["Delta/Omega"], loops["X1"]],
            "phase_zero_nearest_row": list(phase0), "detuning_difference": dx, "parity_difference": dy,
            "Lipschitz_slope_that_explains_all_difference_if_phase_invariant": dy / dx},
        "trace_norm_audit": parity_audit()}


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, float):
        return float(f"{value:.12g}")
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    mode = parser.parse_args()
    result = clean(run())
    target = HERE / "results.json"
    if mode.check:
        assert result == json.loads(target.read_text(encoding="utf-8"))
        print("3240 verified")
    else:
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
