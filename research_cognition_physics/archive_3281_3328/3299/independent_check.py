"""Exact integer Gauss accounting and few-port spectroscopy in a compact tensor register."""
import argparse
import json
from itertools import permutations, product
from math import pi
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent


def diff(a, axis):
    return np.roll(a, 1, axis=axis) - a


def divergence(field):
    return np.stack([sum(diff(field[i, j], i) for i in range(3)) for j in range(3)])


def incident_gate(side, b, a=1):
    delta = np.zeros((side,) * 3, dtype=int)
    delta[0, 0, 0] = 1
    curl = [0 * delta for _ in range(3)]
    right, left = (a + 1) % 3, (a + 2) % 3
    curl[right] = diff(delta, left)
    curl[left] = -diff(delta, right)
    field = np.zeros((3, 3, side, side, side), dtype=int)
    for i in range(3):
        field[i, b] += curl[i]
        field[b, i] += curl[i]
    return field, -divergence(field)


def endpoint_measurement(h, initial, final, gap_prediction):
    eig, v = np.linalg.eigh(h)
    gap = eig[1] - eig[0]
    assert gap > 0
    time = pi / gap_prediction
    phases = np.exp(-1j * (eig - eig[0]) * time)
    evolved = v @ (phases * v[initial, :])
    assert abs(np.vdot(evolved, evolved) - 1) < 1e-10
    return {
        "gap_exact_finite_basis": float(gap),
        "gap_leading_path_prediction": gap_prediction,
        "gap_relative_error": gap_prediction / float(gap) - 1,
        "predicted_transfer_time": time,
        "target_probability_at_predicted_time": float(abs(evolved[final]) ** 2),
        "source_probability_at_predicted_time": float(abs(evolved[initial]) ** 2),
        "ground_doublet_weight_on_two_endpoints":
            float(np.sum(v[np.ix_([initial, final], [0, 1])] ** 2) / 2),
    }


def skew_protocol(u, penalty, t, radius):
    # The bounds respect a,b -> 1-a,-1-b, the exact exchange of the two endpoints.
    states = list(product(range(-radius, radius + 2), range(-radius - 1, radius + 1)))
    index = {state: i for i, state in enumerate(states)}
    q = np.array([a + b for a, b in states])
    d = np.array([a - b for a, b in states])
    diag = (2*u + 6*penalty)*q*q + 4*u*((d - 1)**2 - 1)
    h = np.diag(diag.astype(float))
    for i, (a, b) in enumerate(states):
        for dest in [(a + 1, b), (a, b + 1)]:
            if dest in index:
                h[i, index[dest]] = h[index[dest], i] = -t
    denominator = 6*penalty - 2*u
    prediction = 4*t*t / denominator
    a, b = index[0, 0], index[1, -1]
    result = endpoint_measurement(h, a, b, prediction)
    projected = h[np.ix_(q == 0, q == 0)]
    assert np.count_nonzero(projected - np.diag(np.diag(projected))) == 0
    result.update(basis_size=len(states), single_partner_virtual_cost=denominator,
                  strictly_projected_hopping_norm=0)
    return result


def shifted(pair, axis, sign):
    e, n = pair
    return (sign*np.roll(e, 1, axis=axis+2), sign*np.roll(n, 1, axis=axis+1))


def short_paths(side):
    partners, anchored = {}, []
    for a, b in product(range(3), repeat=2):
        e, n = incident_gate(side, b, a)
        anchored.append((e.astype(np.int8), n.astype(np.int8)))
        for location in product(range(side), repeat=3):
            shifted_n = np.roll(n, location, axis=(1, 2, 3)).astype(np.int8)
            shifted_e = np.roll(e, location, axis=(2, 3, 4)).astype(np.int8)
            for sign in (-1, 1):
                signed_n = sign*shifted_n
                partners[signed_n.tobytes()] = (sign*shifted_e, signed_n)
    assert len(partners) == 18*side**3
    three_returns = 0
    for e1, n1 in anchored:
        inverse_e, _ = partners[(-n1).tobytes()]
        assert not np.any(e1 + inverse_e)
        for e2, n2 in partners.values():
            third = partners.get((-(n1+n2)).tobytes())
            if third is not None:
                assert not np.any(e1+e2+third[0])
                three_returns += 1
    return {
        "distinct_signed_partner_patterns": len(partners),
        "triple_checks_first_gate_fixed_at_origin_and_positive": len(anchored)*len(partners),
        "triples_returning_partner_to_zero_in_that_orientation": three_returns,
        "two_or_three_step_partner_returns_changing_E": 0,
    }


def skew_gram(side):
    origin = np.zeros(side, dtype=int)
    origin[0] = 1
    derivative = diff(origin, 0)
    curl = np.stack([-derivative, 0*derivative, derivative])
    electric, matter = [], []
    for b in (0, 2):
        ell = np.zeros((3, 3, side), dtype=int)
        ell[:, b] += curl
        ell[b, :] += curl
        electric.append(ell.ravel())
        matter.append(-diff(ell[0]+ell[2], 1))
    np.testing.assert_array_equal(matter[0], matter[1])
    gram = np.array(electric) @ np.array(electric).T
    np.testing.assert_array_equal(gram, [[12, -4], [-4, 12]])
    assert np.sum(matter[0]**2) == 12
    return {"electric_gram": gram.tolist(), "shared_partner_norm_squared": 12}


def material_closure(side):
    wx = incident_gate(side, 0)
    wz = incident_gate(side, 2)
    gates = [shifted(wx, 2, 1), tuple(-g for g in wx), shifted(wz, 0, -1), wz]
    all_e = sum(g[0] for g in gates)
    all_n = sum(g[1] for g in gates)
    assert not np.any(all_n) and not np.any(divergence(all_e))
    s = np.zeros((side,) * 3, dtype=int)
    s[0, 0, 0] = 1
    target = np.zeros_like(all_e)
    target[0, 0] = -2*diff(diff(s, 2), 2)
    target[2, 2] = -2*diff(diff(s, 0), 0)
    target[0, 2] = target[2, 0] = 2*diff(diff(s, 0), 2)
    np.testing.assert_array_equal(target, all_e)
    e_fields, partners = [], []
    for mask in range(16):
        selected = [g for j, g in enumerate(gates) if mask & (1 << j)]
        e = sum((g[0] for g in selected), start=np.zeros_like(all_e))
        n = sum((g[1] for g in selected), start=np.zeros_like(all_n))
        assert not np.any(divergence(e) + n)
        e_fields.append(e)
        partners.append(n)
    partner_norms = [int(np.sum(n*n)) for n in partners]
    assert [i for i, val in enumerate(partner_norms) if val == 0] == [0, 15]
    return e_fields, partner_norms, wz


def cubic_protocol(e_fields, partner_norms, u, penalty, t):
    target = e_fields[-1]
    diag = np.array([u*(np.sum(e*e) - np.sum(e*target))/2 + penalty*n/2
                     for e, n in zip(e_fields, partner_norms)])
    assert diag[0] == 0 and diag[-1] == 0 and min(diag[1:-1]) > 0
    np.testing.assert_array_equal(diag, diag[::-1])
    h = np.diag(diag)
    for mask in range(16):
        for bit in range(4):
            h[mask, mask ^ (1 << bit)] = -t
    denominators = []
    for path in permutations(range(4)):
        mask, product_cost = 0, 1.0
        for bit in path[:-1]:
            mask |= (1 << bit)
            product_cost *= diag[mask]
        denominators.append(product_cost)
    prediction = 2 * t**4 * sum(1/cost for cost in denominators)
    result = endpoint_measurement(h, 0, 15, prediction)
    result.update(minimum_intermediate_cost=float(min(diag[1:-1])),
                  distinct_four_step_paths=len(denominators),
                  intermediate_costs_by_bitmask=diag.tolist())
    return result


def calculate(cfg):
    u, t = cfg["U"], cfg["K1"]/8
    e, n2, (wz, nz) = material_closure(cfg["cubic_torus_side"])
    short = short_paths(cfg["cubic_torus_side"])
    raw_norms = [int(np.sum(wz*wz)), int(np.sum(nz*nz))]
    assert raw_norms == [12, 10]
    costs = [skew_protocol(u, penalty, t, r)
             for penalty in cfg["skew_V"] for r in cfg["skew_basis_half_widths"]]
    width_pairs = [costs[2*i:2*i + 2] for i in range(len(cfg["skew_V"]))]
    convergence = max(abs(a["gap_exact_finite_basis"]-b["gap_exact_finite_basis"])
                      for a, b in width_pairs)
    assert convergence < 1e-9
    cubic = {str(v): cubic_protocol(e, n2, u, v, t) for v in cfg["cubic_V"]}
    assert cubic[str(cfg["holdout_V"])]["target_probability_at_predicted_time"] > .999
    for v, rows in zip(cfg["skew_V"], width_pairs):
        for row in rows:
            row["V"] = v
    return {
        "unbiased_single_Xyz_cubic": {
            "field_Frobenius_norm_squared": raw_norms[0],
            "partner_norm_squared": raw_norms[1],
            "work_of_one_prepared_integer_shift": (u*raw_norms[0] + cfg["main_V"]*raw_norms[1])/2,
            "sum_partner_components": [int(a.sum()) for a in nz],
            "gauss_residual_squared": int(np.sum((divergence(wz)+nz)**2)),
            "gauss_violation_squared_if_partner_is_omitted": int(np.sum(divergence(wz)**2)),
        },
        "skew_two_port": costs,
        "skew_real_space": skew_gram(cfg["skew_quotient_sites"]),
        "cubic_short_path_enumeration": short,
        "max_gap_difference_between_skew_truncations": convergence,
        "cubic_four_port_full_16_state_model": cubic,
        "cubic_partner_norm_squared_by_bitmask": n2,
        "cubic_final_divergence_free_field_norm_squared": int(np.sum(e[-1]**2)),
    }


def compare(recorded, actual):
    if isinstance(actual, dict):
        assert actual.keys() == recorded.keys()
        for k in actual:
            compare(recorded[k], actual[k])
    elif isinstance(actual, list):
        assert len(actual) == len(recorded)
        for a, b in zip(recorded, actual):
            compare(a, b)
    else:
        np.testing.assert_allclose(recorded, actual, rtol=3e-6, atol=1e-9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", "--check", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    data = calculate(cfg)
    dest = HERE/"independent_results.json"
    if args.verify:
        compare(json.loads(dest.read_text(encoding="utf-8")), data)
    else:
        dest.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("PASS cubic integer closure, four-gate finite spectroscopy and two-gate skew quotient.")
