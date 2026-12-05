"""Finite, local compensation for logical fluxes on thermally populated integer links."""
import argparse
import hashlib
import json
from math import exp, pi, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads((HERE / path).read_text(encoding="utf8"))


def strip_routes():
    routes = []
    for turn in range(5):
        bottom = [int(i < turn) for i in range(4)]
        top = [int(i >= turn) for i in range(4)]
        vertical = [int(i == turn) for i in range(5)]
        routes.append(bottom + top + vertical)
    return np.array(routes, dtype=int)


def divergence(n):
    values = np.zeros((2, 5), dtype=int)
    for row in range(2):
        for x in range(4):
            v = n[4*row+x]
            values[row, x] += v
            values[row, x+1] -= v
    values[0] += n[8:]
    values[1] -= n[8:]
    return values


def calculate():
    contract = load("inputs.json")
    thermal = load(contract["thermal_model"])
    proof = load(contract["thermal_certificate"])["cube"]
    strip = load(contract["path_calibration"])
    assert strip["end_displacement"] == [4, 1, 0]
    assert strip["uniform_hopping_in_units_g"] == [1, 1, 1, 1]
    theta = thermal["k_B_T_over_link_stiffness"]
    cap = thermal["finite_edge_limit"]
    bank = 2*cap - 1
    routes = strip_routes()
    shifts = routes-routes[0]
    assert all(not divergence(q).any() for q in shifts)
    # Every addressed edge and every allowed prior value, including the two guards.
    for q in (-1, 0, 1):
        for m in range(-cap+1, cap):
            n = m+q
            h = bank-(n*n-m*m)
            assert -cap <= n <= cap and 0 <= h <= 2*bank
            assert h+n*n == bank+m*m
    # Build the actual local pattern matcher. Only the four participating
    # link registers are inspected at a given contact.
    hopping = np.zeros((5, 5))
    for i in range(4):
        local = [i, 4+i, 8+i, 9+i]
        u, v = shifts[i, local], shifts[i+1, local]
        assert np.count_nonzero(v-u) == 4
        for j, q in enumerate(shifts):
            if np.array_equal(q[local], u):
                target = q.copy()
                target[local] = v
            elif np.array_equal(q[local], v):
                target = q.copy()
                target[local] = u
            else:
                continue
            idx = np.flatnonzero(np.all(shifts == target, axis=1))
            assert len(idx) == 1 and abs(j-int(idx[0])) == 1
            hopping[j, idx[0]] = 1
    assert np.allclose(hopping, hopping.T) and hopping.sum() == 8
    # With source path plus a thermal excitation cycle this is generally not
    # a degenerate field-energy shell. Verify the separate physical accounts.
    background = routes[0] + 3*(routes[1]-routes[0]) - 2*(routes[4]-routes[3])
    field = background + shifts
    stores = bank - (field**2 - background**2)
    assert np.min(stores) >= 0 and np.max(stores) <= 2*bank
    assert np.all(field**2+stores == background**2+bank)
    field_levels = [int(v) for v in (field**2).sum(axis=1)]
    assert len(set(field_levels)) > 1
    eig, modes = np.linalg.eigh(hopping)
    u = (modes*np.exp(-1j*pi*eig)) @ modes.T
    detector = np.diag(shifts[:, 12])
    p = np.diag(u.conj().T @ detector @ u).real
    success = (1+p[0]-p[1])/2
    # Source has a five-link feasible path. Poisson and tail controls in
    # round 2124 are uniform in the translated integer cycle lattice.
    delta = proof["dual_tail_upper"]
    r = (1+delta)/(1-delta)
    edge_tail = 2*r*exp(-(cap-sqrt(contract["charge_manhattan_distance"]))**2/(2*theta))
    reject_all = proof["edge_count"] * edge_tail
    reject_strip = 13*edge_tail / (1-reject_all)
    fail_cap = 2.0e-16
    assert reject_strip < fail_cap and success > 0.9227
    return {"links":int(routes.shape[1]), "bank_half_K_units_initial_and_max":[bank,2*bank],
            "local_reference_levels":2*cap+1,
            "nonuniform_source_example_field_energies_in_half_K":field_levels,
            "linkwise_combined_energy_exact": True,
            "infinite_field_any_edge_cut_tail_bound":float(format(reject_all,".10g")),
            "finite_field_strip_headroom_failure_upper_outward":fail_cap,
            "read_one_source_0_or_1":[round(float(x),11) for x in p[:2]],
            "equal_prior_success_including_unfiltered_trials_lower":0.9227,
            "field_alone_is_maintained_at_equilibrium_during_operation":False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    raw = json.dumps(calculate(), ensure_ascii=False, indent=2) + "\n"
    dest = HERE / "results.json"
    if checking:
        if raw != dest.read_text(encoding="utf8"):
            raise SystemExit("finite link or transport results differ")
    else:
        dest.write_text(raw, encoding="utf8")
    print(hashlib.sha256(raw.encode()).hexdigest()[:12])
