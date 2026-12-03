"""One finite even U(1) gate and two-station work which-branch test."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PORTS = (("0", 0), ("N", -1), ("N", 1), ("C", -1), ("C", 1))


def sector(state):
    left, right, flux, work = state
    ql, qr = [s if t == "C" else 0 for t, s in (left, right)]
    parity = sum(t == "C" for t, _ in (left, right)) % 2
    energies = {"0": 0, "N": 2, "C": 6}
    return ql - flux, qr + flux, parity, energies[left[0]] + energies[right[0]] + flux**2 + work


def make_gate():
    states = list(itertools.product(PORTS, PORTS, range(-3, 4), range(49)))
    indices = {v: i for i, v in enumerate(states)}
    perm = np.arange(len(states))
    edges = 0
    for i, (left, right, n, w) in enumerate(states):
        t, s = left
        if right != ("0", 0) or t == "0":
            continue
        if t == "N":
            nxt = (("C", s), ("C", -s), n + s, w - (10 + (n+s)**2 - n**2))
        else:
            nxt = (("C", s), ("N", -s), n, w - 2)
        j = indices.get(nxt)
        if j is None:
            continue
        assert i != j and perm[i] == i and perm[j] == j
        perm[i], perm[j] = j, i
        edges += 1
    assert np.array_equal(perm[perm], np.arange(len(states)))
    assert all(sector(v) == sector(states[j]) for v, j in zip(states, perm))
    return states, indices, perm, edges


def cost(s):
    return 10 + (2+s)**2 - 2**2


def paid_state_perm(s, w, states, indices, perm):
    return states[perm[indices[(("N", s), ("0", 0), 2, w)]]]


def result():
    states, indices, perm, edges = make_gate()
    orders = {}
    for s in (1, -1):
        left = paid_state_perm(s, 22, states, indices, perm)
        right = paid_state_perm(-s, left[-1], states, indices, perm)
        assert right[-1] == 0 and left[-1] == 22-cost(s)
        orders[str(s)] = {"half_quanta_paid": [cost(s), cost(-s)], "final_bank": right[-1]}
    equal_budget = {}
    for s in (1, -1):
        shared_a = paid_state_perm(s, 30, states, indices, perm)
        shared_b = paid_state_perm(-s, shared_a[-1], states, indices, perm)
        local = [paid_state_perm(t, 15, states, indices, perm)[-1] for t in (s, -s)]
        assert sum(local) == shared_b[-1] == 8
        equal_budget[str(s)] = {"sealed_remaining": local, "shared_remaining": shared_b[-1]}
    # End states of the two paid banks, in an energy basis. Each initial bank
    # spans 17 consecutive half quanta starting at 15; shift by 8 connects
    # three points of the longest path. Sine vector saturates its numerical radius.
    width = 17
    psi = np.zeros(49)
    psi[[15, 23, 31]] = [.5, 1/math.sqrt(2), .5]
    def paid(w):
        return np.r_[psi[w:], np.zeros(w)]
    psi1, psi2 = paid(cost(1)), paid(cost(-1))
    tag1, tag2 = np.kron(psi1, psi2), np.kron(psi2, psi1)
    coherence = float(np.dot(tag1, tag2))
    t = np.diag(np.ones(width-8), 8)
    cap = max(np.linalg.eigvalsh((t+t.T)/2))
    assert abs(cap-math.cos(math.pi/(math.ceil(width/8)+1))) < 1e-13
    assert abs(coherence-cap**2) < 1e-13
    rows = {}
    for budget, k in [("shared_energy_eigenstate", 1.), ("two_sealed_eigenstates", 0.),
                      ("two_sealed_optimal_17_level_product_banks", coherence)]:
        rho = np.array([[1, k], [k, 1]])/2
        plus = np.ones(2)/math.sqrt(2)
        ent = np.array([1,0,0,1])/math.sqrt(2)
        joint = np.zeros((4,4))
        joint[np.ix_([0,3],[0,3])] = rho
        rows[budget] = {"joint_exchange_plus": round(float(plus@rho@plus), 9),
                        "Bell_partner_fidelity": round(float(ent@joint@ent), 9)}
    return {"round": 1915, "finite_basis_dimension": len(states),
            "paired_source_image_swaps": edges, "preserved": ["each local Gauss generator", "fermion parity", "energy"],
            "common_work_initial_half_quanta": 22, "orders": orders,
            "same_initial_energy_30_half_quanta": equal_budget,
            "local_workspace_levels": width, "resource_cases": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    wire = (json.dumps(result(), indent=2, sort_keys=True) + "\n").encode()
    path = HERE / "independent_results.json"
    if args.check:
        if wire != path.read_bytes():
            raise SystemExit("comparison failed")
    else:
        path.write_bytes(wire)
    print(hashlib.sha256(wire).hexdigest()[:12])


if __name__ == "__main__":
    main()
