"""Trace the physical Z3 charge and all three electric links around a single plaquette."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STATES = list(itertools.product(range(3), repeat=3))
INDEX = {state: i for i, state in enumerate(STATES)}
SITES = ("A", "B", "C")


def matter(field):
    """The fixed compensating charge at B is -1, in addition to mobile matter."""
    ab, bc, ca = field
    return ((ab - ca) % 3, (bc - ab + 1) % 3, (ca - bc) % 3)


def transfer(delta):
    # Each basis vector includes the matter state required by Gauss' constraint.
    matrix = np.zeros((27, 27))
    for initial in STATES:
        final = tuple((a + b) % 3 for a, b in zip(initial, delta))
        matrix[INDEX[final], INDEX[initial]] = 1
    return matrix


def calculate():
    ident = np.eye(27)
    direct = transfer((0, 0, 1))
    first = transfer((-1, 0, 0))
    second = transfer((0, -1, 0))
    detour = second @ first
    wilson = transfer((1, 1, 1))
    field_energy = 2 * ident - wilson - wilson.T
    assert np.array_equal(direct, wilson @ detour)
    for op in (direct, first, second, detour, wilson):
        assert np.array_equal(op.T @ op, ident)
        assert np.array_equal(field_energy @ op, op @ field_energy)
    assert np.allclose(np.linalg.eigvalsh(field_energy), [0]*9 + [3]*18)
    r_sector = [e for e in STATES if matter(e) == (2, 1, 1)]
    l_sector = [e for e in STATES if matter(e) == (1, 1, 2)]
    assert r_sector == [(t, t, (t+1) % 3) for t in range(3)]
    assert len(l_sector) == 3
    # j labels the common electric offset, recorded coherently in a neutral qutrit.
    initial = np.zeros((27, 3))
    for j, e in enumerate(r_sector):
        initial[INDEX[e], j] = 1 / np.sqrt(3)
    out_d = direct @ initial
    out_v = detour @ initial
    assert np.array_equal(out_d @ out_d.T, out_v @ out_v.T)
    assert np.array_equal(out_d.T @ out_d, out_v.T @ out_v)
    assert np.allclose(np.vdot(out_d, out_v), 0)
    assert np.array_equal(wilson @ out_v, out_d)
    for out, expected in [(out_d, 0), (out_v, 2)]:
        for i, j in zip(*np.nonzero(out)):
            e = STATES[i]
            assert e in l_sector
            assert (e[0]-j) % 3 == expected
    exc = field_energy / 3
    ground = ident - exc
    restricted_distance = 0.
    for projector in (ground, exc):
        a, b = (projector @ out_d).ravel(), (projector @ out_v).ravel()
        delta = np.outer(a, a) - np.outer(b, b)
        restricted_distance += np.abs(np.linalg.eigvalsh(delta)).sum() / 2
    assert np.isclose(restricted_distance, 1 / np.sqrt(3))
    for theta in (0., 0.31, 2*np.pi/3, np.pi):
        drift = ground + np.exp(-1j*theta)*exc
        for out, expected in [(out_d, 0), (out_v, 2)]:
            propagated = drift @ out
            freq = sum(abs(propagated[i, j])**2 for i, e in enumerate(STATES)
                       for j in range(3) if (e[0]-j) % 3 == expected)
            assert np.isclose(freq, (5 + 4*np.cos(theta))/9)
    proper_subsets = list(itertools.chain(itertools.combinations(range(3), 1),
                                          itertools.combinations(range(3), 2)))
    cuts = {}
    r_matter = matter(r_sector[0])
    for subset in proper_subsets:
        name = "".join(SITES[i] for i in subset)
        changes = set()
        for e in r_sector:
            col = INDEX[e]
            for op in (direct, detour):
                final = STATES[int(np.argmax(op[:, col]))]
                changes.add(sum(matter(final)[i] - r_matter[i] for i in subset) % 3)
        assert len(changes) == 1
        cuts[name] = changes.pop()
    # A coherent reference, uniformly superposed across the original three fluxes.
    plus = initial.sum(axis=1)
    assert np.allclose(direct @ plus, detour @ plus)
    # Logical check in the original ordered Y basis, with a neutral last-site flip.
    birth = np.eye(4)[:, [1, 2]]
    left = np.kron(birth, np.eye(2)) @ birth
    right = np.kron(np.eye(2), birth) @ birth
    assert np.array_equal(left, np.kron(np.eye(4), [[0, 1], [1, 0]]) @ right)
    return {
        "physical_electric_basis_size": len(STATES),
        "mobile_leaf_charges_R_then_L": [list(r_matter), list(matter(l_sector[0]))],
        "fixed_compensating_charge_at_B_mod3": 2,
        "local_transfers_AB_BC_CA": {"direct": [0, 0, 1], "detour": [-1, -1, 0]},
        "electric_charge_changes_all_oriented_cuts_mod3": cuts,
        "plaquette_energy_eigenvalue_and_multiplicity_in_units_J": [[0, 9], [3, 18]],
        "flux_and_partner_joint_overlap_for_entangled_input": 0,
        "separate_electric_or_partner_trace_distance_for_same_input": 0,
        "joint_AB_minus_partner_read_for_direct_then_detour_mod3": [0, 2],
        "best_equal_prior_joint_read_if_all_effects_commute_with_HB": round(float((1+restricted_distance)/2), 12),
        "raw_correct_address_rate_for_3JT_over_hbar_equal_2pi_over_3": "1/3",
        "common_route_visibility_for_equal_plus_electric_input": 1,
        "route_visibility_for_flux_with_maximally_entangled_neutral_partner": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    result_path = HERE / "independent_results.json"
    if args.check:
        if result != json.loads(result_path.read_text(encoding="utf-8")):
            raise SystemExit("Recorded independent results differ")
        signature = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
        print("1880 independent verified", signature[:12])
    else:
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
