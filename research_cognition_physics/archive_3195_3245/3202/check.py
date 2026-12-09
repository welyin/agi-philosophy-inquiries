"""Encode a fixed-charge qubit and propagate it on the exact ring-flip component."""
import argparse
from itertools import product
import importlib.util
import json
from math import factorial, pi
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE / "inputs.json").read_bytes())
spec = importlib.util.spec_from_file_location("original_packet", HERE / INPUT["verified_graph_implementation"])
packet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packet)


def local_cycles(na, neighbors, edge_index):
    cycles = []
    for start in range(len(neighbors)):
        paths = [(start,)]
        for _ in range(5):
            paths = [p+(v,) for p in paths for v in neighbors[p[-1]] if v > start and v not in p]
        for path in paths:
            if path[-1] not in neighbors[start] or path[1] > path[-1]:
                continue
            pairs = list(zip(path, path[1:]+path[:1]))
            edges = [edge_index[tuple(sorted(pair))] for pair in pairs]
            displacement = sum((1 if a < na else -1) * np.array(packet.INPUT["bond_vectors"][e%4])
                               for (a, _), e in zip(pairs, edges))
            if np.any(displacement):
                continue
            mask = sum(1 << e for e in edges)
            half = sum(1 << e for e in edges[::2])
            cycles.append((path, mask, half))
    return sorted(cycles)


def verify_writer(bits, edges, count):
    pairs = INPUT["pairs_in_cycle_order"]
    rails = list(product((0,1),repeat=3))
    energy = []
    for rail in rails:
        state = bits.copy()
        for occupied, pair in zip(rail, pairs):
            for edge in pair:
                state[edge] ^= occupied
        energy.append(packet.energy(packet.charges(state,edges,count)))
    current = np.eye(8,dtype=complex)[:,[0,4]]
    durations = []
    for stage in INPUT["write_command"]:
        target = stage["target"]
        detuning = stage["coupling_gap_in_Jzz"]
        coupling = detuning/(2*np.sqrt(3))
        duration = pi/(2*coupling)
        matrix = np.diag(np.array(energy) + stage["bias_in_Jzz"]*np.array([r[target] for r in rails]))
        for i in range(8):
            matrix[i,i^(1 << (2-target))] = coupling
        levels, vecs = np.linalg.eigh(matrix)
        current = (vecs*np.exp(-1j*duration*levels))@vecs.T@current
        durations.append(round(duration,10))
    expected = np.eye(8)[:,[0,7]]
    overlap = expected.T@current
    assert np.allclose(abs(overlap),np.eye(2))
    corrected = current @ np.diag(np.exp(-1j*np.angle(np.diag(overlap))))
    assert np.allclose(corrected,expected)
    return {"onsite_energies_in_Jzz": energy, "pulse_times_in_hbar_over_Jzz":durations,
            "phase_of_written_one_relative_to_zero": round(float(np.angle(overlap[1,1]/overlap[0,0])),10)}


def propagate(states, neighbors, codewords, mask):
    index = {word:i for i,word in enumerate(states)}
    adjacency = np.zeros((len(states), len(states)))
    local = [w&mask for w in codewords]
    for j,w in enumerate(states):
        for other in neighbors(w):
            adjacency[index[other],j] = 1
    assert np.array_equal(adjacency,adjacency.T)
    outside = [i for i,w in enumerate(states) if w&mask not in local]
    powers = np.eye(len(states),dtype=int)[:,[index[w] for w in codewords]]
    leading = []
    for n in range(1,4):
        powers = adjacency.astype(int) @ powers
        leading.append((powers[outside].T@powers[outside]/factorial(n)**2).tolist())
    assert leading[0]==[[0,0],[0,0]] and np.isclose(leading[1][0][0],0.5)
    assert leading[1][1][1]==0 and np.isclose(leading[2][1][1],1/3)
    levels, vecs = np.linalg.eigh(-adjacency)
    readouts = []
    for time in INPUT["free_evolution_times_in_hbar_over_g"]:
        amplitudes = (vecs*np.exp(-1j*time*levels))@vecs[[index[w] for w in codewords]].T
        kraus = {}
        for state, amplitude in zip(states, amplitudes):
            if state&mask not in local:
                continue
            k = kraus.setdefault(state&~mask,np.zeros((2,2),complex))
            k[local.index(state&mask)] = amplitude
        effect = sum(k.conj().T@k for k in kraus.values())
        ideal = np.cos(time)*np.eye(2)+1j*np.sin(time)*np.array([[0,1],[1,0]])
        fidelity = sum(abs(np.trace(ideal.conj().T@k))**2 for k in kraus.values())/4
        success = np.trace(effect).real/2
        assert 0 <= fidelity <= success+1e-12
        readouts.append({"time":time, "success_range":[round(float(x),9) for x in np.linalg.eigvalsh(effect)],
                         "bell_success":round(float(success),9),"bell_overlap_including_loss":round(fidelity,9),
                         "bell_overlap_given_success":round(fidelity/success,9)})
    return leading, readouts


def calculate():
    na, coords, edges, neighbors = packet.graph(packet.INPUT["conventional_box"])
    bits = list(map(int,packet.INPUT["expected_final_bits_in_edge_order"]))
    a,b = INPUT["opening_exchange"]
    assert bits[a]!=bits[b] and set(edges[a]) & set(edges[b])
    bits[a],bits[b] = bits[b],bits[a]
    charge = packet.charges(bits,edges,len(coords))
    assert all(charge[v]==1 for v in INPUT["charged_vertices"])
    edge_index = {tuple(sorted(pair)):i for i,pair in enumerate(edges)}
    cycles = local_cycles(na, neighbors, edge_index)
    ring = next(row for row in cycles if list(row[0])==INPUT["material_hexagon"])
    assert sum(charge[v] for v in ring[0]) == 3
    mask = ring[1]
    word = sum(1 << i for i,b in enumerate(bits) if b)
    assert word&mask in (ring[2],mask^ring[2])
    def next_states(w):
        return [w^m for _,m,half in cycles if w&m in (half,m^half)]
    visited, frontier = {word}, {word}
    while frontier:
        frontier = {n for v in frontier for n in next_states(v)} - visited
        visited.update(frontier)
    for w in visited:
        arrows = [(w>>i)&1 for i in range(len(edges))]
        assert packet.charges(arrows,edges,len(coords)) == charge
    assert len(visited)==64 and len(cycles)==128
    leading, out = propagate(sorted(visited),next_states,[word,word^mask],mask)
    return {"sites":len(coords),"elementary_hexagons":len(cycles),"component_dimension":len(visited),
            "logical_bitstring": [bits[i] for pair in INPUT["pairs_in_cycle_order"] for i in pair],
            "writer":verify_writer(bits,edges,len(coords)), "leakage_path_grams":leading,"storage":out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = calculate()
    if args.check:
        assert results == json.loads((HERE / "results.json").read_bytes())
    else:
        print(json.dumps(results, indent=2))
