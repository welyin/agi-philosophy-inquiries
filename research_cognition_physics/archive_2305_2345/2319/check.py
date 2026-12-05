"""Four physical daughter packets, a shared link, and neutral exchange spectra."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(rel):
    return json.loads((HERE / rel).read_bytes())


def close(actual, expected, atol=3e-12):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)


def number(x):
    y = round(float(x), 9)
    return y if y else 0.0


def parity(order):
    return (-1)**sum(i > j for k, i in enumerate(order) for j in order[k+1:])


def helmert():
    return np.array([[1, 1, 1], [-1, 1, 1], [0, -2, 1], [0, 0, -3]]) / np.sqrt([2, 6, 12])


def four_packet_code(coords):
    """Columns indexed by a free fundamental index, then a logical index."""
    omit = np.zeros((81, 3, 4))
    for free_slot in range(4):
        for triple in itertools.permutations(range(3)):
            for gauge in range(3):
                labels = list(triple)
                labels.insert(free_slot, gauge)
                row = np.ravel_multi_index(labels, (3,)*4)
                omit[row, gauge, free_slot] = (-1)**free_slot * parity(triple)/np.sqrt(6)
    gram = 4*np.eye(4)/3 - np.ones((4, 4))/3
    close(np.einsum("xai,xbj->aibj", omit, omit), np.einsum("ab,ij->aibj", np.eye(3), gram))
    code = (np.sqrt(3)/2*(omit @ coords)).reshape(81, 9)
    close(code.T @ code, np.eye(9))
    return code


def material_packets(cfg):
    source = importlib.util.spec_from_file_location("old_six", HERE / cfg["packet_source"])
    old = importlib.util.module_from_spec(source)
    source.loader.exec_module(old)
    leaves = old.physical_basis()[:, 1:4]
    singlet = np.array([0, 1, -1, 0])/np.sqrt(2)
    daughter = np.kron(leaves, singlet[:, None])
    pauli = (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))
    for site in range(8):
        block = np.moveaxis(daughter.reshape((2,)*8+(3,)), site, 0).reshape(2, -1, 3)
        for spin in pauli:
            close(np.einsum("ait,ab,bis->ts", block.conj(), spin, block), 0.)
    close(daughter.conj().T @ daughter, np.eye(3))
    return old


def check_exchange(code, coords):
    edges = list(itertools.combinations(range(4), 2))
    projectors = []
    for a, b in edges:
        swapped = code.reshape((3,)*4+(9,)).swapaxes(a, b).reshape(81, 9)
        root = coords[a]-coords[b]
        projectors.append(np.outer(root, root)/2)
        close((code+swapped)/2, code @ np.kron(np.eye(3), projectors[-1]))
    return edges, projectors


def synthesize(target, edges, projectors, coords):
    lifted = coords @ target @ coords.T
    weights = [-2*lifted[a, b] for a, b in edges]
    close(sum(w*p for w, p in zip(weights, projectors)), target)
    return [number(w) for w in weights]


def loading(coords):
    swap = np.eye(9).reshape(3, 3, 3, 3).swapaxes(0, 1).reshape(9, 9)
    plain, signed = np.zeros((9, 9)), np.zeros((9, 9))
    for p in itertools.permutations(range(4)):
        d = coords.T @ np.eye(4)[list(p)] @ coords
        term = np.kron(d, parity(p)*d.T) / 24
        plain += term
        signed += parity(p)*term
    close(plain, 0.)
    close(signed, swap/3)
    return number((24/32/3)**2)


def prefix_edge_dimensions():
    sectors = {(0, 0, 0): 1}
    dimensions = [1]
    for k in range(1, 5):
        new = Counter()
        for shape, copies in sectors.items():
            for row in range(3):
                if row and shape[row] == shape[row-1]:
                    continue
                child = list(shape)
                child[row] += 1
                new[tuple(child)] += copies
        sizes = {}
        for i, j, l in new:
            sizes[i, j, l] = (i-j+1)*(j-l+1)*(i-l+2)//2
        assert sum(sizes[s]*m for s, m in new.items()) == 3**k
        dimensions.append(sum(n*n for n in sizes.values()))
        if k < 4:
            assert max(new.values()) < 3
        sectors = new
    assert sectors[2, 1, 1] == 3 and sizes[2, 1, 1] == 3
    return dimensions


def calculate():
    cfg = read("inputs.json")
    old = material_packets(cfg)
    previous = read(cfg["dwell_input"])
    prior_dwell = read(cfg["dwell_holdout"])
    prior_heat = read(cfg["thermal_holdout"])["calibration_batches"]
    coords = helmert()
    code = four_packet_code(coords)
    edges, projectors = check_exchange(code, coords)
    # Check the physical intertwiner for a non-real special unitary.
    u = old.unitary(np.array([[0, 1j, 0], [-1j, 0, 2], [0, 2, 0]]), .41)
    close(np.kron(np.kron(u, u), np.kron(u, u)) @ code, code @ np.kron(u, np.eye(3)))
    # Complete four-use link on the occupied sector: the low input gauge and a
    # conjugate high index remain on the edge. Sum over gauges checks isometry.
    stinespring = np.zeros((9, 81, 9))
    for a in range(3):
        for j in range(3):
            stinespring[3*a+j, :, 3*a:3*a+3] = code[:, 3*j:3*j+3]/np.sqrt(3)
    close(np.einsum("ehi,ehj->ij", stinespring, stinespring), np.eye(9))
    channel = np.einsum("ehi,ekj->hkij", stinespring, stinespring)
    # Compare all 81 input matrix units, including logical off-diagonal terms.
    for a, b, l, m in itertools.product(range(3), repeat=4):
        expected = np.zeros((9, 9))
        if a == b:
            expected[l::3, m::3] = np.eye(3)/3
        close(channel[:, :, 3*a+l, 3*b+m], code @ expected @ code.T)
    P = np.ones((3, 3))/3
    B = np.diag(previous["singlet_shifts"])
    weights = {name: synthesize(mat, edges, projectors, coords) for name, mat in (("P", P), ("B", B))}
    def h(r):
        return previous["rank_one_frequency_in_clock_units"]*P + previous["count_slope_in_clock_units"]*(r-previous["baseline"])*B
    Q = old.unitary(h(14), previous["rank_one_phase_time"])
    V = old.unitary(h(10), previous["hold_time"])
    conj_v = Q @ V @ Q.conj().T
    overlap = np.trace((conj_v @ V).conj().T @ V @ conj_v)/3
    close([overlap.real, overlap.imag], prior_dwell["composite_order_trace"], 1e-9)
    thermal = []
    for i, batch in enumerate(prior_heat, 1):
        beta = i*np.log(5/4)
        z = [np.exp(-beta*np.linalg.eigvalsh(h(r))).sum()*3 for r in cfg["window"]]
        curvature = z[0]*z[2]/z[1]**2
        close(curvature, batch["raw_three_bin_ratio"], 1e-9)
        thermal.append(number(curvature))
    energies = cfg["edge_energies"]
    work = [2-e for e in energies]
    assert min(work) == 0 and work[0] == work[-1] == 2
    assert all(4*7+14+1+w+e == 45 for w, e in zip(work, energies))
    for route in prior_dwell["daughter_parent_work_radiation_closed_paths"]:
        assert all(3*7+role+w+r+1 == 45 for role, w, r in route)
    return {"round": 2319, "spins_in_the_four_daughter_packets": 32,
            "step_edge_active_dimensions_for_all_inputs": prefix_edge_dimensions(),
            "final_edge_dimension_on_encountered_code": 9,
            "same_work_ladder_during_crossing": work, "bare_total_energy": 45,
            "signed_32_path_write_probability_given_ready": loading(coords),
            "unsigned_write_probability_between_the_two_selected_sectors": 0,
            "pairs_one_based": [[a+1, b+1] for a, b in edges],
            "whole_packet_symmetric_parity_weights": weights,
            "receiver_order_overlap": [number(overlap.real), number(overlap.imag)],
            "receiver_raw_three_bin_ratios": thermal,
            "static_one_leaf_pair_exchange_compression": "I/2",
            "physical_measurement": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    contents = (json.dumps(calculate(), indent=2, allow_nan=False)+"\n").encode()
    destination = HERE / "results.json"
    if parser.parse_args().check:
        if contents != destination.read_bytes():
            raise SystemExit("2319 mismatch")
    else:
        with destination.open("xb") as out:
            out.write(contents)
    print("2319", hashlib.sha256(contents).hexdigest()[:12])
