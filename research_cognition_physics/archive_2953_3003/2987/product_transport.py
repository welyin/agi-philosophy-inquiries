"""Which four single-spin transports can preserve the full spin-one multiplicity?"""
import argparse
import functools
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)
PAULI = (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))


def product(factors):
    return functools.reduce(np.kron, factors)


def spin(component, site):
    return product([component if j == site else I for j in range(4)])


def rotation(axis, angle):
    n = np.asarray(axis, dtype=float)
    n /= np.linalg.norm(n)
    generator = sum(x * p for x, p in zip(n, PAULI))
    return math.cos(angle/2)*I - 1j*math.sin(angle/2)*generator


def rodrigues(g):
    return np.array([[np.trace(p @ g @ q @ g.conj().T).real/2 for q in PAULI] for p in PAULI])


def solve():
    r = json.loads((HERE.parent / "2986" / "results.json").read_bytes())
    gamma = r["active_seam_angle"]
    components = [sum(spin(p, i) for i in range(4))/2 for p in PAULI]
    casimir = sum(j@j for j in components)
    energies, vectors = np.linalg.eigh(casimir)
    code = vectors[:, np.isclose(energies, 2)]
    assert code.shape == (16, 9)
    projector = code @ code.conj().T
    rho = projector/9
    cov = {}
    for i, j in itertools.combinations(range(4), 2):
        c = np.array([[np.trace(rho @ spin(p, i) @ spin(q, j)).real
                       for q in PAULI] for p in PAULI])
        np.testing.assert_allclose(c, -np.eye(3)/9, atol=1e-14)
        cov[f"{i+1}{j+1}"] = c.diagonal().tolist()
    common = rotation([1, -2, 3], .8)
    twist = rotation([0, 0, 1], gamma)
    cases = {"common": [common]*4, "one_relative": [twist, I, I, I],
             "noncommuting": [common, twist@common, common@twist, I]}
    rows = {}
    for label, us in cases.items():
        rotated = product(us)
        lost = (np.eye(16)-projector) @ rotated @ code
        worst = float(np.linalg.norm(lost, ord=2)**2)
        rotations = list(map(rodrigues, us))
        spread = max(np.linalg.norm(np.eye(3)-u@v.T, ord=2)
                     for u, v in itertools.combinations(rotations, 2))
        bound = float((spread/18)**2)
        assert worst+1e-14 >= bound
        rows[label] = {"worst_leak_probability": worst, "uniform_state_lower_bound": bound}

    # Basis order on pairs is uu, ud, du, dd.
    plus = np.array([0, 1, 1, 0])/math.sqrt(2)
    minus = np.array([0, 1, -1, 0])/math.sqrt(2)
    seed = np.kron(plus, minus)
    assert np.linalg.norm(projector@seed-seed) < 1e-14
    pair_analyzer = np.eye(4)+(1j-1)*np.outer(minus, minus)
    sign_read = np.diag([0, 1, -1, 0])
    readouts = {}
    for label, angle in [("tree", 0.), ("positive", gamma), ("negative", -gamma)]:
        after = product([rotation([0, 0, 1], angle), I, I, I])@seed
        out = np.kron(pair_analyzer, np.eye(4))@after
        response = float(np.vdot(out, np.kron(sign_read, np.eye(4))@out).real)
        leaked = float(np.linalg.norm((np.eye(16)-projector)@after)**2)
        assert abs(response - math.sin(angle)) < 1e-14
        assert abs(leaked - math.sin(angle/2)**2) < 1e-14
        readouts[label] = {"P_updown_minus_downup": response, "leak": leaked}
    assert abs(rows["one_relative"]["worst_leak_probability"]-readouts["positive"]["leak"]) < 1e-14
    return {"pair_correlations": cov, "general_bounds": rows, "pair_interference": readouts}


def check(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            check(actual[key], saved[key])
    else:
        np.testing.assert_allclose(actual, saved, atol=1e-13, rtol=1e-10)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    args = p.parse_args()
    data = solve()
    target = HERE / "product_transport_results.json"
    if args.write:
        with target.open("x", encoding="utf8") as out:
            out.write(json.dumps(data, indent=2)+"\n")
    else:
        check(data, json.loads(target.read_bytes()))
        print("All six pair tensors, product-transport obstruction and phase-sensitive readout verified.")
