"""Resolve the actual six-store gate graph and compute a conditional clock signal."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def native():
    prior = HERE.parent / "../archive_2486_2525/2516"
    spec = importlib.util.spec_from_file_location("native2516", prior / "check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    machine = module.TwoTracks(json.loads((prior / "inputs.json").read_bytes()))
    new = json.loads((HERE.parent / "../archive_2486_2525/2517/inputs.json").read_bytes())
    edges = list(machine.edges)
    for j, pair in enumerate(new["column_active_words"]):
        edges.append(machine.edges_for([j, j+3], *pair))
    return machine, edges


def component(index, neighbors, allowed):
    seen = {index}
    queue = [index]
    while queue:
        i = queue.pop()
        add = (neighbors[i] & allowed) - seen
        seen.update(add)
        queue.extend(add)
    return seen


def evolution(h, angle):
    values, vectors = np.linalg.eigh(h)
    return (vectors * np.exp(-1j * angle * values)) @ vectors.conj().T


def optical_phase_rate(settings, positions):
    k = [1/z - 2/(z - 1) + 1/(z - 2) for z in positions]
    area_scale = settings["spacing_m"]
    delta_e = 6.62607015e-34 * settings["level_frequency_hz"]
    angular_freq = 2 * math.pi * settings["probe_transition_hz"]
    rad_per_s = abs(k[0] - k[1]) * angular_freq * 6.67430e-11 * delta_e / (area_scale * 299792458**4)
    return k, rad_per_s


def calculate(cfg):
    m, edges = native()
    connections = [set() for w in m.basis]
    for left, right in edges:
        for i, j in zip(left, right):
            connections[i].add(j)
            connections[j].add(i)
    raw = m.index[tuple(map(int, cfg["source"]))]
    whole = component(m.blank, connections, set(range(len(m.basis))))
    relevant = sorted(whole)
    index = {w: j for j, w in enumerate(relevant)}
    sites = np.array([[w[i] + w[i+3] for i in range(3)]
                      for w in (m.basis[j] for j in relevant)])
    q = sites[:, 0] - 2
    assert np.array_equal(sites, 2 + np.outer(q, [1,-2,1]))
    protected = {j for j in relevant if q[index[j]] == 0}
    out_sector = component(m.blank, connections, protected)
    start_sector = component(raw, connections, protected)
    assert (len(whole), len(out_sector), len(start_sector)) == (8, 4, 2)
    assert out_sector.isdisjoint(start_sector)
    hs = []
    for left, right in edges:
        h = np.zeros((len(relevant), len(relevant)))
        for a, b in zip(left, right):
            if a in index:
                h[index[a], index[b]] = h[index[b], index[a]] = 1
        hs.append(h)
    mid = hs[0] + hs[1]
    initial = np.eye(len(relevant))[:, index[raw]]
    setup = evolution(hs[3], math.pi/2) @ initial
    finish = evolution(hs[2], math.pi/2)
    full = math.pi/2
    output = finish @ evolution(mid, full) @ setup
    assert np.isclose(abs(output[index[m.blank]])**2, 1)
    q_rows = np.flatnonzero(q)
    b_cols = [index[i] for i in out_sector]
    coupling = np.linalg.norm(mid[np.ix_(q_rows, b_cols)], ord=2)
    assert np.isclose(coupling, math.sqrt(2))
    for kept in (hs[2], hs[3], hs[4]):
        assert np.allclose(kept[np.ix_(q_rows, b_cols)], 0)
    angle = cfg["quarter_test_angle"]
    at_probe = evolution(mid, angle) @ setup
    populations = abs(at_probe)**2
    probe_action = np.exp(1j * cfg["readout_phase"] * q)
    contrast = np.dot(populations, probe_action)
    leakage = populations[q != 0].sum()
    assert np.isclose(leakage, 0.5) and np.isclose(populations @ q, 0)
    coherent_out = finish @ evolution(mid, full - angle) @ (probe_action * at_probe)
    raw_blank = (1 + abs(coherent_out[index[m.blank]])**2) / 2
    assert np.isclose(raw_blank, (1+abs(contrast)**2)/2)
    # Mid-window average from an independent numerical time integration.
    grid = np.linspace(0, full, 257)
    leak_function = [np.sum(abs((evolution(mid, t) @ setup)[q_rows])**2) for t in grid]
    measured_average = np.mean((np.array(leak_function[:-1]) + leak_function[1:])/2)
    leak_bound = 1/(coupling * full)**2
    assert np.isclose(measured_average, 0.25) and measured_average >= leak_bound
    kernels, rad_per_s = optical_phase_rate(cfg["scale_example"], cfg["baseline_clock_positions_in_lattice_steps"])
    assert np.isclose(kernels[0]-kernels[1], 1/20)
    # The relative clock phase fixes interference, but not the back-action of either arm.
    clock_phases = cfg["readout_phase"] * np.asarray(kernels) / (kernels[0] - kernels[1])
    clock_returns = [abs(np.dot(populations, np.exp(1j*k*q)))**2 for k in clock_phases]
    assert np.isclose(np.mean(clock_returns), 5/16)

    def names(items):
        return sorted("".join(map(str, m.basis[i])) for i in items)
    return {"profile_safe_source_component":names(start_sector),
            "profile_safe_blank_component":names(out_sector),
            "reachable_outside_profile":names(whole-protected),
            "integrated_middle_leakage_mean":round(float(measured_average),9),
            "bounded_gate_minimum_leakage_mean_for_same_duration":round(float(leak_bound),9),
            "halfway_source_mean":round(float(populations @ q),9)+0.0,
            "halfway_source_variance":round(float(populations @ (q**2)),9),
            "halfway_probe_X":round(float(contrast.real),9)+0.0,
            "blank_after_probe_unread":round(float(raw_blank),9),
            "uncompensated_two_clock_blank_return":round(float(np.mean(clock_returns)),9),
            "clock_difference_kernel":round(kernels[0]-kernels[1],9),
            "illustrative_gravity_phase_rad_per_second":float(f"{rad_per_s:.7g}"),
            "pi_phase_dwell_seconds":float(f"{math.pi/rad_per_s:.7g}")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    output = (json.dumps(calculate(cfg), indent=2) + "\n").encode()
    result = HERE / "results.json"
    if args.check:
        assert result.read_bytes() == output
    else:
        result.write_bytes(output)
    print("2566 main", hashlib.sha256(output).hexdigest()[:12])
