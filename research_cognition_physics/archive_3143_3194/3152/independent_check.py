"""Global centre and two calibrated pure-momentum charges in the five-angle ring."""

import argparse
import json
from fractions import Fraction as F
from itertools import product
from pathlib import Path


def dot(a, b):
    return sum((x*y for x, y in zip(a, b)), F())


def mv(a, v):
    return [dot(row, v) for row in a]


def solve(matrix, values):
    a = [[F(x) for x in row] + [F(y)] for row, y in zip(matrix, values)]
    size = len(values)
    for j in range(size):
        pivot = next(i for i in range(j, size) if a[i][j])
        a[j], a[pivot] = a[pivot], a[j]
        a[j] = [x/a[j][j] for x in a[j]]
        for i in range(size):
            if i != j:
                coeff = a[i][j]
                a[i] = [x-coeff*v for x, v in zip(a[i], a[j])]
    return [row[-1] for row in a]


def reconstruct():
    dim = 5
    basis = [[int(i == j) for j in range(dim)] for i in range(dim)]
    colour = basis[0]
    weak = [0, 0, -1, 1, 0]
    a4 = [[F(1) if i == j else F(-1, 2) if abs(i-j) == 1 else F(0)
           for j in range(4)] for i in range(4)]
    fifth_row_plus = [0, 0, F(1, 2), 0]
    fifth_row_minus = [F(1, 7)]*4
    d = [(a+b)/2 for a, b in zip(fifth_row_plus, fifth_row_minus)]
    x = solve(a4, d)
    g55 = 2 + dot(d, x)
    g = [row+[entry] for row, entry in zip(a4, d)] + [d+[g55]]
    # E=G+B in one integral triangular A4 convention; the centre test only uses integrality there.
    e = [[2*a4[i][j] if i < j else a4[i][j] if i == j else F(0)
          for j in range(4)]+[fifth_row_minus[i]] for i in range(4)]
    e.append(fifth_row_plus+[g55])
    k = list(zip(*e))  # G-B.
    for i, j in product(range(dim), repeat=2):
        assert (e[i][j]+k[i][j])/2 == g[i][j]
    calibration = [[2*g[j][i] for j in range(5)] for i in (0,1,3)]+[colour,weak]
    y = solve(calibration, [0,0,0,-2,3])
    assert y == [-2,-4,-6,-3,0]
    def record(m, w):
        ell = [a+b for a, b in zip(m, mv(k,w))]
        t = (ell[0]+2*ell[1]) % 3
        weak_parity = ell[3] % 2
        q = dot(y, ell)
        assert t.denominator == weak_parity.denominator == q.denominator == 1
        gamma_turns = (t/3 + weak_parity/2 + q/6) % 1
        assert gamma_turns == F(w[4], 2) % 1
        return int(t), int(weak_parity), int(q), gamma_turns
    zero = [0]*5
    # All ten independent generators suffice, since each centre phase is a character.
    cohort = [record(m,zero) for m in basis] + [record(zero,w) for w in basis]
    transparent = []
    for a,b,k6 in product(range(3),range(2),range(6)):
        if all((F(a*t,3)+F(b*d2,2)+F(k6*q,6)).denominator == 1 for t,d2,q,_ in cohort):
            transparent.append([a,b,k6])
    assert transparent == [[0,0,0],[1,0,4],[2,0,2]]
    levels = [dot(m,solve(g,m)) for m in (colour,weak)]
    gap = levels[0]-levels[1]
    assert gap == F(39,1960)
    right, left = [], []
    for u in range(4):
        for v in range(u,4):
            for sign in (-1,1):
                w = [sign*int(u <= i <= v) for i in range(4)]+[0]
                for collection, mat in ((left,e),(right,k)):
                    if all(entry.denominator == 1 for entry in mv(mat,w)):
                        collection.append(w)
    assert len(left) == 8 and not right
    probe_data = {}
    for name, m, w in (("colour",colour,zero),("weak",weak,zero),("odd_w5",zero,basis[4])):
        t, d2, q, turns = record(m,w)
        probe_data[name] = {"triality":t,"doublet_parity":d2,"six_Y":q,
                            "gamma_phase_in_turns":str(turns)}
    return {"round":3152, "G55":str(g55), "schur_complement":"2",
            "calibrated_left_cartan_six_Y":[int(i) for i in y],
            "nonabelian_root_counts_left_right":[len(left),len(right)],
            "probes":probe_data, "transparent_a3_b2_sixth_angle":transparent,
            "two_pure_momentum_levels_in_pi_v_over_L":[str(val) for val in levels],
            "colour_minus_weak_in_pi_v_over_L":str(gap),
            "gap_decimal":round(float(gap),10)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    rendered = json.dumps(reconstruct(), indent=2, ensure_ascii=False) + "\n"
    if args.check:
        if path.read_text(encoding="utf-8") != rendered:
            raise SystemExit("3152 independent check differs")
        print("3152 independent check passed")
    else:
        path.write_text(rendered,encoding="utf-8")


if __name__ == "__main__":
    main()
