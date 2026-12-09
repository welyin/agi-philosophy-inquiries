"""Microscopic compact ring dynamics in tiled, Gauss-matched diamond cells."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
CELL = json.loads((HERE/CFG["source_lattice"]).read_text(encoding="utf8"))


def build(length):
    directions = np.array(CELL["A_to_B_vectors"])
    origins = np.vstack([np.array(CELL["tetrahedron_A_origins"])+[4*x,0,0] for x in range(length)])
    centers, signs, keys, adj = [], [], {}, defaultdict(list)
    for i, point in enumerate(origins):
        for typ, d in enumerate(directions):
            b = tuple((point+d) % [4*length,4,4])
            j = keys.setdefault(b, len(origins)+len(keys))
            e = len(centers)
            centers.append((point+d/2)/4)
            signs.append(d)
            adj[i].append((j,e,d))
            adj[j].append((i,e,-d))
    loops = {}
    def walk(v, start, visited, path, net):
        if len(path)==6:
            if v==start and not np.any(net):
                types = set(range(4)) - {e%4 for e in path}
                assert len(types)==1
                a, b = (sum(1 << e for e in path[k::2]) for k in (0,1))
                loops[tuple(sorted(path))] = (min(a,b),max(a,b),types.pop())
            return
        for w, e, d in adj[v]:
            if w not in visited or (len(path)==5 and w==start):
                walk(w,start,visited|{w},path+[e],net+d)
    for start in range(len(origins)):
        walk(start,start,{start},[],np.zeros(3,dtype=int))
    rules = list(loops.values())
    initial = sum(CFG["unit_cell_seed"] << (16*x) for x in range(length))
    assert all(sum(initial>>e&1 for _,e,_ in row)==2 for row in adj.values())
    states, index, transitions = [initial], {initial:0}, []
    for i, bits in enumerate(states):
        for a,b,typ in rules:
            mask = a | b
            if bits & mask in (a,b):
                nxt = bits ^ mask
                j = index.get(nxt)
                if j is None:
                    j = len(states)
                    index[nxt] = j
                    states.append(nxt)
                if j>i:
                    transitions.append((i,j,typ))
    cfgs = np.array([[((bits>>e)&1)-0.5 for e in range(len(centers))] for bits in states])
    return cfgs, np.asarray(transitions), np.asarray(centers), np.asarray(signs)/math.sqrt(3), len(rules)


def charge_lines(cfgs, centers, axes, length):
    wave = np.exp(2j*math.pi*centers[:,0]/length) / math.sqrt(len(centers))
    y = cfgs @ (wave * axes[:,1])
    z = cfgs @ (wave * axes[:,2])
    return {"y": y-y.mean(), "z": z-z.mean(), "diagonal": ((y-y.mean())+(z-z.mean()))/math.sqrt(2),
            "antidiagonal": ((y-y.mean())-(z-z.mean()))/math.sqrt(2)}


def moments(lines, transitions, rates):
    i,j,t = transitions.T
    result = {}
    for name, val in lines.items():
        diff = val[i]-val[j]
        weighted = rates[t]*diff
        applied = np.zeros_like(val)
        np.add.at(applied,i,weighted)
        np.add.at(applied,j,-weighted)
        zero = np.mean(abs(val)**2)
        first = np.vdot(diff, weighted).real / len(val)
        second = np.mean(abs(applied)**2)
        components = np.bincount(t,weights=abs(diff)**2,minlength=4)/len(val)
        result[name] = {"zero":zero,"first":first,"second":second,
                        "first_by_orientation_at_unit_rate":components.tolist()}
    return result


def pulse_work(val, transitions, rates):
    """Switch on each real spatial quadrature separately and add their returned work."""
    i, j, typ = transitions.T
    weights = rates[typ]
    duration = CFG["pulse_duration_in_inverse_mean_ring_energy"]
    size = len(val)
    ground = np.ones(size, dtype=complex) / math.sqrt(size)

    def apply_h(state):
        difference = weights * (state[i] - state[j])
        out = np.zeros_like(state)
        np.add.at(out, i, difference)
        np.add.at(out, j, -difference)
        return out

    total = 0.
    for spatial_pattern in (val.real, val.imag):
        drive = CFG["pulse_amplitude_in_mean_ring_energy"] * spatial_pattern
        degree = np.bincount(i,weights, minlength=size) + np.bincount(j,weights, minlength=size)
        norm_bound = duration * (2 * degree.max() + abs(drive).max())
        assert math.exp(norm_bound) * norm_bound**61 / math.factorial(61) < 1e-13
        state = term = ground.copy()
        for k in range(1,61):
            term = (-1j * duration/k) * (apply_h(term) + drive * term)
            state = state + term
        work = np.vdot(state, apply_h(state)).real
        switch_work = np.dot(drive, abs(ground)**2 - abs(state)**2)
        assert abs(np.linalg.norm(state)-1) < 1e-13 and abs(work-switch_work) < 1e-12
        total += work
    return total


def run():
    output = {}
    for length in CFG["boxes_in_conventional_cells"]:
        configs, edges, centers, axes, ring_count = build(length)
        lines = charge_lines(configs, centers, axes, length)
        assert np.allclose(configs @ axes,(configs @ axes)[0])
        data = {"arrows":len(axes), "states":len(configs), "hexagons":ring_count,
                "transitions_by_orientation":np.bincount(edges[:,2]).tolist()}
        for label, rates in CFG["couplings_in_omitted_bond_order"].items():
            rates = np.asarray(rates)
            data[label] = moments(lines, edges, rates)
            for key, val in lines.items():
                data[label][key]["finite_pulse_work"] = pulse_work(val, edges, rates)
        for axis in ("y","z"):
            for key in ("zero","first","finite_pulse_work"):
                assert abs(data["A"][axis][key]-data["B"][axis][key]) < 1e-13
        assert abs(data["A"]["diagonal"]["first"]/data["B"]["diagonal"]["first"]-3) < 1e-12
        assert abs(data["A"]["antidiagonal"]["first"]/data["B"]["antidiagonal"]["first"]-1/3) < 1e-12
        output[str(length)] = data
    return output


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys() == b.keys()
        for k in a:
            verify(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-9,atol=2e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    destination = HERE/"results.json"
    values = run()
    if parser.parse_args().check:
        verify(values,json.loads(destination.read_text(encoding="utf8")))
    else:
        destination.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
    print("3236: common ice ground state, matched axial energies and resolved oblique ring exchanges")
