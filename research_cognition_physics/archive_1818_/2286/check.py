"""Compatibility of overlapping three-dimer interfaces and charge of a displaced domain."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def previous_basis(path):
    spec = spec_from_file_location("six_spin_source", HERE / path)
    original = module_from_spec(spec)
    spec.loader.exec_module(original)
    return original.physical_basis()


def two_triplet_projector(i, j, size=4):
    order = [i, j]+[k for k in range(size) if k not in {i,j}]
    view = np.eye(3**size).reshape((3,)*size+(-1,)).transpose(order+[size]).reshape(3**size, -1)
    pair = np.eye(3).ravel()/np.sqrt(3)
    return view.T @ np.kron(np.outer(pair,pair),np.eye(3**(size-2))) @ view


def role_test(n):
    books = []
    for roles in product(range(2), repeat=n):
        allowed = sum(sum(roles[(i+j)%n] for j in range(3)) == 1 for i in range(n))
        books.append((roles, allowed))
    perfect = [r for r, c in books if c == n]
    assert len(perfect) == 3
    imperfect_max = max(c for _, c in books if c < n)
    assert imperfect_max == 4
    ab, bc, cd, da = [two_triplet_projector(i,j) for i,j in [(0,1),(1,2),(2,3),(3,0)]]
    np.testing.assert_allclose(ab@bc@ab, ab/9, atol=2e-14)
    bound = (3+np.sqrt(17)/3)/6
    total = (2*ab+bc+2*cd+da)/6
    best = np.linalg.eigvalsh(total)[-1]
    np.testing.assert_allclose(best, bound, atol=2e-14)
    # Four physical spin-one sites. A and B are the two normalized pair matchings.
    a = np.einsum("ij,kl->ijkl",np.eye(3),np.eye(3)).ravel()/3
    b = np.einsum("jk,li->ijkl",np.eye(3),np.eye(3)).ravel()/3
    lam = 6*bound
    witness = a + .75*(lam-4)*b
    np.testing.assert_allclose(total@witness, bound*witness, atol=2e-14)
    return {"exact_role_words": ["".join(map(str,w)) for w in perfect],
            "most_eligible_windows_for_an_imperfect_word": imperfect_max,
            "best_full_window_probability": round(float(best),12),
            "separate_pairs_baseline": round(float(a@total@a),12)}


def displaced_domain(n, cells, m, modes):
    x = np.arange(n)
    incoming = (x%3 < m).astype(int)
    state = incoming.copy()
    currents = np.zeros(n,dtype=int)
    for first in range(0,3*cells,3):
        for site in range(first+m-1, first-1, -1):
            assert state[site] == 1 and state[site+1] == 0
            state[site:site+2] = [0,1]
            currents[site] += 1
    diff = state-incoming
    np.testing.assert_array_equal(diff, np.roll(currents,1)-currents)
    scaled = diff+np.roll(diff,1)+np.roll(diff,2)
    expected = np.zeros(n,dtype=int)
    expected[:m] = -1
    expected[3*cells:3*cells+m] = 1
    np.testing.assert_array_equal(scaled,expected)
    penalty = int(scaled @ scaled)
    assert penalty == 2*m
    affine_work = int(diff @ x)
    assert affine_work == m*cells == int(sum(currents))
    coeffs = []
    for mode in modes:
        k = 2*np.pi*mode/n
        actual = diff@np.exp(1j*k*x)
        endpoint = np.expm1(1j*k*3*cells)
        assert abs(endpoint) > .01
        f = actual/endpoint
        np.testing.assert_allclose(f,np.expm1(1j*m*k)/np.expm1(3j*k),atol=1e-13)
        coeffs.append(round(float(abs(f)),12))
    return diff, {"elementary_hops": int(sum(currents)), "left_filtered_in_e": -m/3,
                  "final_defect_cost_in_units_of_J": penalty, "linear_potential_work_in_e_slope": affine_work,
                  "right_filtered_in_e": m/3, "unit_sharp_contact_counts": sorted(set(map(int,currents))),
                  "resolved_effective_charge_magnitudes": coeffs}


def run():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    basis = previous_basis(cfg["six_spin_material"])
    s = np.array([0,1,-1,0])/np.sqrt(2)
    ps = np.outer(s,s)
    count = sum(np.kron(np.eye(4**k),np.kron(ps,np.eye(4**(2-k)))) for k in range(3))
    physical_count = basis.conj().T@count@basis
    np.testing.assert_allclose(physical_count,np.diag([3,1,1,1,0]),atol=5e-14)
    physical = np.eye(64).reshape((2,)*6+(64,))
    interaction = sum((-1)**(a+b)*physical.swapaxes(a,b).reshape(64,64)/2
                      for a in (0,1) for b in (2,3))
    source = basis.conj().T @ interaction @ basis
    comm = np.linalg.norm(physical_count@source-source@physical_count,2)
    np.testing.assert_allclose(comm,2*np.sqrt(3))
    n, cells = cfg["domain_ring_sites"], cfg["translated_cells"]
    assert n%3 == 0 and 0 < 3*cells+2 < n and cfg["charges_in_e_per_marked_site"] == 1
    rows = [displaced_domain(n,cells,m,cfg["probe_wave_numbers_in_ring_units"]) for m in (1,2)]
    hole = np.zeros(n,dtype=int)
    for j in range(0, 3*cells, 3):
        hole[j+2] += 1
        hole[j+3] -= 1
    whole_transfer = rows[1][0]-hole
    expected = np.zeros(n,dtype=int)
    expected[0], expected[3*cells] = -1,1
    np.testing.assert_array_equal(whole_transfer,expected)
    return {"compatibility":role_test(cfg["dimer_count_for_joint_sector_test"]),
            "singlet_count_nonconservation_operator_norm": round(float(comm),12),
            "conditional_counted_charge_by_bulk_filling": [r for _,r in rows],
            "endpoint_difference_between_two_same_bulk_patterns_in_e":1}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    file=HERE/"results.json"
    if parser.parse_args().check:
        if raw!=file.read_bytes():
            raise SystemExit("Role or transfer certificate changed")
    else:
        file.write_bytes(raw)
    print("2286",sha256(raw).hexdigest()[:12])
