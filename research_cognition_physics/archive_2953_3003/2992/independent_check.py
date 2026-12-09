"""Labeled three-particle propagation and independent antisymmetric color coincidence tests."""
import argparse
import functools
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I3 = np.eye(3, dtype=complex)
P = list(itertools.permutations(range(3)))
ZETA = np.exp(2j*math.pi/3)


def product(mats):
    return functools.reduce(np.kron, mats)


def parity(p):
    return (-1)**sum(p[i]>p[j] for i in range(3) for j in range(i+1, 3))


def antisymmetric_state():
    eps = np.zeros((3, 3, 3), complex)
    for p in P:
        eps[p] = parity(p)/math.sqrt(6)
    return eps.ravel()


def pair_success(a, b):
    flip = np.eye(9).reshape(3, 3, 3, 3).swapaxes(0, 1).reshape(9, 9)
    projector = (np.eye(9)-flip)/2
    u = np.kron(a, b)
    actual = float(np.trace(projector @ u @ projector @ u.conj().T).real / 3)
    predicted = (3+abs(np.trace(a.conj().T@b))**2)/12
    assert abs(actual-predicted) < 1e-13
    return actual


def full_hamiltonian(ws, u, t):
    local = []
    for w in ws:
        zero = np.zeros((3, 3))
        local.append(-t*np.block([[zero, w.conj().T], [w, zero]]))
    h = sum(product([local[j] if j==k else np.eye(6) for j in range(3)]) for k in range(3))
    counts = np.array([sum(i>=3 for i in v) for v in itertools.product(range(6), repeat=3)])
    return h + np.diag(u*counts*(3-counts))


def spatial_spectrum(u, t):
    labels = list(itertools.product(range(2), repeat=3))
    h = np.diag([float(u*sum(v)*(3-sum(v))) for v in labels])
    for i, v in enumerate(labels):
        for j in range(3):
            dest = list(v)
            dest[j] = 1-dest[j]
            h[labels.index(tuple(dest)), i] = -t
    return np.linalg.eigh(h)


def solve():
    cfg = json.loads((HERE/"independent_inputs.json").read_bytes())
    omega = ZETA
    second = np.diag([1, 1, omega])
    variants = {"same_axis": [I3, second, np.diag([1, 1, omega**2])],
                "different_axis": [I3, second, np.diag([1, omega, omega])]}
    unit = cfg["single_hop"]
    epsilon = antisymmetric_state()
    start_ids = [np.ravel_multi_index(v,(6, 6, 6)) for v in itertools.product(range(3), repeat=3)]
    end_ids = [np.ravel_multi_index(tuple(i+3 for i in v),(6, 6, 6))
               for v in itertools.product(range(3), repeat=3)]
    rows = {}
    for u in cfg["split_pair_costs"]:
        vals, vec = spatial_spectrum(u, unit)
        gap = float(vals[1]-vals[0])
        t = math.pi/gap
        amp = (vec @ (np.exp(-1j*vals*t)*vec[0]))[-1]
        full = abs(amp)**2
        slot = {"gap": gap, "clock": t, "arrival": float(full), "trits": {}}
        for name, ws in variants.items():
            pair = [pair_success(ws[i], ws[j]) for i, j in itertools.combinations(range(3), 2)]
            overlap = np.vdot(epsilon,product(ws)@epsilon)
            es, ev = np.linalg.eigh(full_hamiltonian(ws, u, unit))
            out = ev @ (np.exp(-1j*es*t)*(ev[start_ids].conj().T @ epsilon))
            mass = float(np.linalg.norm(out[end_ids])**2)
            joint = float(abs(np.vdot(epsilon, out[end_ids]))**2)
            assert np.allclose(pair, .5)
            np.testing.assert_allclose([mass, joint], [full, full*abs(overlap)**2], atol=1e-10)
            slot["trits"][name] = {"pair_rates": pair, "volume_given_arrival": float(abs(overlap)**2),
                                 "joint_volume_and_arrival": joint}
        assert abs(slot["trits"]["same_axis"]["volume_given_arrival"])<1e-25
        assert abs(slot["trits"]["different_axis"]["volume_given_arrival"]-.25)<1e-12
        rows[str(u)] = slot
    return rows


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key], b[key])
    else:
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    args = p.parse_args()
    results = solve()
    dest = HERE/"independent_results.json"
    if args.write:
        with dest.open("x", encoding="utf8") as out:
            out.write(json.dumps(results, indent=2)+"\n")
    else:
        compare(results, json.loads(dest.read_bytes()))
        print("2992 full 216 states: spatial arrival and independent pair/triple color checks passed.")
