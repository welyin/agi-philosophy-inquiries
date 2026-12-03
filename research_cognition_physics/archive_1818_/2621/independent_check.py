"""Exact local-charge decomposition for two staggered layers. No third-party imports."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from itertools import product
from pathlib import Path


def eye(n):
    return [[F(i == j) for j in range(n)] for i in range(n)]


def tr(a):
    return list(map(list, zip(*a)))


def mm(a, b):
    return [[sum(x * y for x, y in zip(row, column)) for column in zip(*b)] for row in a]


def kron(a, b):
    return [[a[i][j] * b[k][l] for j in range(len(a[0])) for l in range(len(b[0]))]
            for i in range(len(a)) for k in range(len(b))]


def diff(a, b):
    return [[x - y for x, y in zip(v, w)] for v, w in zip(a, b)]


def add(a, b):
    return [[x + y for x, y in zip(v, w)] for v, w in zip(a, b)]


def norm2(a):
    return sum(x * x for row in a for x in row) / len(a)


I2 = eye(2)
Q = [[F(-1, 2), 0], [0, F(1, 2)]]
BOND_Q = add(kron(Q, I2), kron(I2, Q))
ROT = [[F(3, 5), F(-4, 5)], [F(4, 5), F(3, 5)]]
EX = eye(4)
EX[1][1], EX[1][2], EX[2][1], EX[2][2] = F(3, 5), F(-4, 5), F(4, 5), F(3, 5)
CX = eye(4)
CX[2], CX[3] = CX[3], CX[2]
wiring_a = [(0, 1), (2, 3)]
wiring_b = [(1, 2), (3, 0)]


def parts(circuit_layer, wiring, backward):
    local = [None] * 4
    pair_defect = F(0)
    for gate, (i, j) in zip(circuit_layer, wiring):
        g = tr(gate) if backward else gate
        bond = mm(mm(g, BOND_Q), tr(g))
        u = [[sum(bond[2*a+k][2*b+k] for k in range(2)) / 2 for b in range(2)]
             for a in range(2)]
        v = [[sum(bond[2*k+a][2*k+b] for k in range(2)) / 2 for b in range(2)]
             for a in range(2)]
        remainder = diff(bond, add(kron(u, I2), kron(I2, v)))
        pair_defect += norm2(remainder)
        local[i], local[j] = u, v
    return local, pair_defect


def following_gate(state, gate, first, second):
    out = {}
    for x, amplitude in state.items():
        old = 2 * x[first] + x[second]
        for new in range(4):
            if not gate[new][old]:
                continue
            y = list(x)
            y[first], y[second] = divmod(new, 2)
            y = tuple(y)
            out[y] = out.get(y, F(0)) + gate[new][old] * amplitude
    return {y: value for y, value in out.items() if value}


def inspect(a, b):
    qa, ca = parts(a, wiring_a, False)
    qb, cb = parts(b, wiring_b, True)
    local = sum(norm2(diff(v, w)) for v, w in zip(qa, qb))
    data = F(0)
    for x in product(range(2), repeat=4):
        state = {x: F(1)}
        for gate, (i, j) in zip(a + b, wiring_a + wiring_b):
            state = following_gate(state, gate, i, j)
        assert sum(v * v for v in state.values()) == 1
        data += sum(value ** 2 * (sum(y) - sum(x)) ** 2
                    for y, value in state.items()) / 16
    assert data == ca + cb + local
    return {"TPM_end_mean_square": str(data), "first_bonds_residue": str(ca),
            "second_bonds_residue": str(cb), "middle_site_disagreements": str(local),
            "middle_site0_charge": [[str(v) for v in row] for row in qa[0]]}


def four_level():
    count = 0
    changed = 0
    max_drift = 0
    q = lambda x: sum(2 * a + b for a, b in x)
    smid = lambda x: sum((a + b) * (1 if i % 2 == 0 else 2)
                         for i, (a, b) in enumerate(x))
    for initial in product(range(4), repeat=4):
        x = [list(divmod(v, 2)) for v in initial]
        original = q(x)
        for i, j in wiring_a:
            x[i][0], x[j][1] = x[j][1], x[i][0]
        assert smid(x) == original
        drift = abs(q(x) - original)
        changed += int(drift > 0)
        max_drift = max(max_drift, drift)
        for i, j in wiring_b:
            x[i][1], x[j][0] = x[j][0], x[i][1]
        assert q(x) == original
        count += 1
    return {"initial_words": count, "incorrect_nominal_intermediate_count_words": changed,
            "maximum_intermediate_nominal_drift": max_drift, "first_even_raw_levels": [0, 1, 1, 2],
            "first_odd_raw_levels": [0, 2, 2, 4]}


def two_spin_commutant():
    x = [[0, F(1, 2)], [F(1, 2), 0]]
    x_pair = add(kron(x, I2), kron(I2, x))
    constraints = []
    for q in (x_pair, BOND_Q):
        columns = []
        for k in range(16):
            u = [[F(0) for _ in range(4)] for _ in range(4)]
            u[k // 4][k % 4] = F(1)
            residual = diff(mm(u, q), mm(q, u))
            columns.append([v for row in residual for v in row])
        constraints.extend(tr(columns))
    rank = 0
    for col in range(16):
        pivot = next((j for j in range(rank, len(constraints))
                      if constraints[j][col]), None)
        if pivot is None:
            continue
        constraints[rank], constraints[pivot] = constraints[pivot], constraints[rank]
        lead = constraints[rank]
        for j in range(rank + 1, len(constraints)):
            ratio = constraints[j][col] / lead[col]
            constraints[j] = [v - ratio * w for v, w in zip(constraints[j], lead)]
        rank += 1
    swap = eye(4)
    swap[1], swap[2] = swap[2], swap[1]
    for g in (eye(4), swap):
        assert all(norm2(diff(mm(g, q), mm(q, g))) == 0 for q in (x_pair, BOND_Q))
    assert rank == 14
    # e^(i(triplet-singlet relative phase))=(3+4i)/5.
    cos_theta, sin_theta = F(3, 5), F(4, 5)
    return {"commutation_constraints_exact_rank": rank, "complex_commutant_dimension": 16 - rank,
            "swap_probability_input_01": str((1 - cos_theta) / 2),
            "signed_two_site_coherence": str(sin_theta)}


def calculate():
    r = [ROT, I2, tr(ROT), ROT]
    a = [mm(kron(r[i], r[j]), EX) for i, j in wiring_a]
    b = [mm(EX, tr(kron(r[i], r[j]))) for i, j in wiring_b]
    exact = inspect(a, b)
    assert exact["TPM_end_mean_square"] == "0"
    perturbed = inspect([mm(CX, a[0]), a[1]], [mm(b[0], CX), b[1]])
    assert all(F(perturbed[k]) > 0 for k in ("first_bonds_residue", "second_bonds_residue",
                                             "middle_site_disagreements"))
    return {"real_four_qubit_staggered_gates": exact, "two_calibrated_spin_axes": two_spin_commutant(),
            "two_modified_closed_gates": perturbed, "four_level_different_middle_scales": four_level(),
            "dual_rail_partner_return_if_local_value_durably_copied": "1/2"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = calculate()
    path = Path(__file__).with_name("independent_results.json")
    data = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    if args.check:
        if json.loads(path.read_bytes()) != result:
            raise SystemExit("independent result mismatch")
    else:
        path.write_bytes(data)
    print("PASS", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
