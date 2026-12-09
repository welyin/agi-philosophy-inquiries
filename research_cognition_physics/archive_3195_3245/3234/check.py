"""Gauge-preserving ring operations, boundary sectors, line weights and phase-pulse work."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def component():
    prev = runpy.run_path(str(HERE / CFG["prior"]))
    source = prev["packet"]
    na, coords, edges, neighbors = source.graph(source.INPUT["conventional_box"])
    bits = list(map(int, source.INPUT["expected_final_bits_in_edge_order"]))
    a, b = prev["INPUT"]["opening_exchange"]
    bits[a], bits[b] = bits[b], bits[a]
    cycles = prev["local_cycles"](na, neighbors, {tuple(sorted(e)): i for i, e in enumerate(edges)})
    region = next(c for c in cycles if list(c[0]) == prev["INPUT"]["material_hexagon"])
    root = sum(v << i for i, v in enumerate(bits))
    def successors(w, pool):
        return [w ^ mask for _, mask, alt in pool if w & mask in (alt, mask ^ alt)]
    states, front = {root}, {root}
    while front:
        front = {n for w in front for n in successors(w, cycles)} - states
        states.update(front)
    states = sorted(states)
    assert len(states) == 64 and len(edges) == 128
    ref = source.charges(bits, edges, len(coords))
    assert all(source.charges([(w >> i) & 1 for i in range(len(edges))], edges, len(coords)) == ref
               for w in states)
    lookup = {w: i for i, w in enumerate(states)}
    ops = {}
    for _, mask, alt in cycles:
        x = np.zeros((len(states), len(states)))
        for i, w in enumerate(states):
            if w & mask in (alt, mask ^ alt):
                x[lookup[w ^ mask], i] = 1
        if x.any():
            assert np.array_equal(x, x.T)
            ops[mask] = x
    return states, edges, cycles, region, ops, successors


def entropy(probs):
    positive = np.asarray(probs)
    positive = positive[positive > 1e-13]
    return float(-positive @ np.log2(positive))


def analyze():
    states, edges, cycles, region, operators, successors = component()
    sites, mask, half = region
    h = -sum(operators.values())
    energies, vectors = np.linalg.eigh(h)
    ground = vectors[:, 0]
    x = operators[mask]
    z = np.array([int(w & mask == half) - int(w & mask == mask ^ half) for w in states])
    flippable = z ** 2
    assert np.array_equal(x @ x, np.diag(flippable))
    incidence = [sum(1 << i for i, ends in enumerate(edges) if (mask >> i) & 1 and v in ends)
                 for v in sites]
    groups = defaultdict(list)
    for i, w in enumerate(states):
        key = tuple((w & links).bit_count() for links in incidence)
        groups[key].append(i)
    internal = [c for c in cycles if not mask & c[1]]
    blocks = []
    for key, indices in sorted(groups.items()):
        rows = sorted({states[i] & mask for i in indices})
        cols = sorted({states[i] & ~mask for i in indices})
        start = cols[0]
        visited, front = {start}, {start}
        while front:
            front = {u for w in front for u in successors(w, internal)} - visited
            visited.update(front)
        assert visited == set(cols)
        assert len(rows) * len(cols) == len(indices)
        where = [(rows.index(states[i] & mask), cols.index(states[i] & ~mask)) for i in indices]
        blocks.append((key, indices, rows, cols, where))

    def reduced(state):
        sectors = []
        tot = ed = 0.0
        for key, indices, rows, cols, where in blocks:
            m = np.zeros((len(rows), len(cols)), dtype=complex)
            for i, (r, c) in zip(indices, where):
                m[r, c] = state[i]
            ev = np.linalg.eigvalsh(m @ m.conj().T)
            p = sum(ev)
            if p > 1e-14:
                ed += p * entropy(ev / p)
            tot += entropy(ev)
            sectors.append(dict(key=key, local_count=len(rows), outside_connected_count=len(cols),
                                probability=p, unnormalized_eigenvalues=ev))
        shannon = entropy([r["probability"] for r in sectors])
        assert abs(shannon + ed - tot) < 1e-10
        return dict(sectors=sectors, total_bits=tot, boundary_bits=shannon, operable_bits=ed)

    base = reduced(ground)
    p = float(ground @ (flippable * ground))
    diagonal = float(ground @ (z * ground))
    ring = float(ground @ x @ ground)
    smaller = 0.5 * (1 - math.hypot(diagonal, ring) / p)
    assert np.isclose(p * entropy([smaller, 1 - smaller]), base["operable_bits"])
    weights = abs(vectors.T @ (x @ ground)) ** 2
    lines = energies - energies[0]
    assert np.isclose(sum(weights), p)
    susceptibility = 2 * np.sum(weights[1:] / lines[1:])
    extra = CFG["kinetic_perturbation"]
    after_levels = np.linalg.eigvalsh(h - extra * x)
    quadratic = -ring * extra - susceptibility * extra ** 2 / 2
    partial = {}
    for cutoff in CFG["spectral_windows"]:
        strength = float(sum(weights[(lines > 1e-10) & (lines <= cutoff)]))
        forecasts = {}
        for err in (0.0, 1e-4):
            lower_p = max(0, ring - err) ** 2 + max(0, strength - err)
            upper_r = math.hypot(abs(diagonal) + err, abs(ring) + err)
            floor = max(0.0, lower_p - upper_r)
            frac = floor / (2 * lower_p) if lower_p else 0
            forecasts[str(err)] = dict(Bell_probability_lower=floor,
                                      ebits_lower=lower_p * entropy([frac, 1 - frac]))
        partial[str(cutoff)] = dict(inelastic=strength, certificates=forecasts)
    pulses = []
    for edge in CFG["local_phase_edges"]:
        assert (mask >> edge) & 1
        n = np.array([(w >> edge) & 1 for w in states])
        sign = 1 - 2 * n
        after = sign * ground
        work = float(after @ h @ after - energies[0])
        incident = [mat for m, mat in operators.items() if (m >> edge) & 1]
        assert np.isclose(work, 2 * sum(ground @ mat @ ground for mat in incident))
        assert np.isclose(reduced(after)["operable_bits"], base["operable_bits"])
        finite = []
        for duration in CFG["pulse_durations"]:
            amplitude = np.pi * CFG["phase_radians_over_pi"] / duration
            e, u = np.linalg.eigh(h + amplitude * np.diag(n))
            out = u @ (np.exp(-1j * e * duration) * (u.T @ ground))
            work_endpoints = amplitude * (ground @ (n * ground) - np.vdot(out, n * out).real)
            deposited = np.vdot(out, h @ out).real - energies[0]
            assert np.isclose(deposited, work_endpoints)
            ent = reduced(out)
            finite.append(dict(time=duration, peak=amplitude, work=deposited, operable=ent["operable_bits"],
                               boundary=ent["boundary_bits"]))
        pulses.append(dict(edge=edge, active_rings=len(incident), ideal_work=work, finite=finite))
    return dict(vertices=sites, active_hexagons=len(operators), available_component=len(states),
                energies=dict(ground=energies[0], gap=lines[1], max_transition=lines[-1]),
                entropy=base, ring=dict(flippable=p, oriented_difference=diagonal,
                                         kinetic=ring, elastic_weight=weights[0],
                                         total_inelastic=sum(weights[1:]),
                                         one_copy_Bell_success=2 * p * smaller),
                spectrum=dict(first_line=lines[1], first_weight=weights[1],
                              finite_window_entanglement=partial,
                              zero_bias_derivative=susceptibility, predicted_energy_shift=quadratic,
                              full_changed_bond_energy=after_levels[0] - energies[0]),
                local_impulses=pulses)


def clean(v):
    if isinstance(v, dict):
        return {k: clean(a) for k, a in v.items()}
    if isinstance(v, (tuple, list, np.ndarray)):
        return [clean(a) for a in v]
    if isinstance(v, (int, np.integer)):
        return int(v)
    return round(float(v), 9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    arg = parser.parse_args()
    path = HERE / "results.json"
    data = clean(analyze())
    if arg.check:
        assert json.loads(path.read_text(encoding="utf-8")) == data
        print("3234 frozen charge component, ring spectra and energy uptake OK")
    else:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
