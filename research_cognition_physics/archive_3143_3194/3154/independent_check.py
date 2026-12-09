"""Test the gauge-current two-port residue against a third physical KK state."""

import argparse
import json
import math
from fractions import Fraction as F
from pathlib import Path


def dot(a,b):
    return sum((x*y for x,y in zip(a,b)),F())


def mv(a,v):
    return [dot(row,v) for row in a]


def solve(mat,v):
    A = [[F(x) for x in row]+[F(y)] for row,y in zip(mat,v)]
    for i in range(len(A)):
        k = next(j for j in range(i,len(A)) if A[j][i])
        A[i],A[k] = A[k],A[i]
        A[i] = [x/A[i][i] for x in A[i]]
        for j in range(len(A)):
            if i != j:
                c = A[j][i]
                A[j] = [x-c*y for x,y in zip(A[j],A[i])]
    return [row[-1] for row in A]


def reconstruct():
    a4 = [[F(1) if i == j else F(-1,2) if abs(i-j) == 1 else F(0)
           for j in range(4)] for i in range(4)]
    d = [F(1,14),F(1,14),F(9,28),F(1,14)]
    x = solve(a4,d)
    g = [row+[y] for row,y in zip(a4,d)]+[d+[2+dot(d,x)]]
    charge = [-2,-4,-6,-3,0]
    spectator = [-y for y in x]+[1]
    currents = [charge,spectator]
    norms = [[2*dot(a,mv(g,b)) for b in currents] for a in currents]
    assert norms == [[30,0],[0,4]]
    A = (2,0,1,0,2)
    B = (0,0,0,0,1)
    C = tuple(a+b for a,b in zip(A,B))
    data = {}
    for key,m in (("A",A),("B",B),("C",C)):
        q,s = [dot(c,m) for c in currents]
        left = q*q/30+s*s/4
        mixed = float(left) + 2/3 * float(q*s) / math.sqrt(120)
        mass2 = dot(m,solve(g,m))
        data[key] = {"KK_m":m, "alpha_prime_times_tree_mass_squared":str(mass2),
                     "current_charges":[str(q),str(s)],
                     "string_soft_charge_norm_squared":str(left),
                     "eft_eta_one_third":round(mixed,10)}
    assert [row["alpha_prime_times_tree_mass_squared"] for row in data.values()] == ["12","1/2","25/2"]
    assert data["C"]["string_soft_charge_norm_squared"] == "43/12"
    return {"round":3154,"current_two_point_matrix":[[int(v) for v in row] for row in norms],
            "states":data,"eft_metric_eigenvalues":["2/3","4/3"],
            "mixed_C_over_string_C":round(data["C"]["eft_eta_one_third"]/(43/12),10),
            "eft_normalized_cross_overlap":"-1/3","string_normalized_cross_overlap":"0"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    output = json.dumps(reconstruct(), ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if path.read_text(encoding="utf-8") != output:
            raise SystemExit("3154 independent result differs")
        print("3154 independent check passed")
    else:
        path.write_text(output,encoding="utf-8")


if __name__ == "__main__":
    main()
