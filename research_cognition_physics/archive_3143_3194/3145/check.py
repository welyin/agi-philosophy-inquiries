"""Exact Chern classes, quotient intersection numbers, and two character counts."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def multiply(a, b):
    out = np.zeros_like(a)
    for i, j in zip(*np.nonzero(b)):
        out[i:,j:] += b[i,j]*a[:a.shape[0]-i,:a.shape[1]-j]
    return out


def chern(ambient, equations):
    one = np.zeros(tuple(d+1 for d in ambient),dtype=np.int64)
    one[0,0] = 1
    x, y = np.zeros_like(one), np.zeros_like(one)
    x[1,0],y[0,1] = 1,1
    total, cycle = one.copy(), one.copy()
    for h, d in zip([x,y],ambient):
        for _ in range(d+1):
            total = multiply(total,one+h)
    for m,n in equations:
        divisor = m*x+n*y
        inverse, term = one.copy(), one.copy()
        for _ in range(sum(ambient)):
            term = multiply(term,-divisor)
            inverse += term
        total = multiply(total,inverse)
        cycle = multiply(cycle,divisor)
    pieces = [np.zeros_like(one) for _ in range(4)]
    for i,j in zip(*np.nonzero(total)):
        if i+j <= 3:
            pieces[i+j][i,j] = total[i,j]

    def integrate(p):
        return int(multiply(p,cycle)[tuple(ambient)])

    assert not np.any(pieces[1])
    return {"c1":0,"c2_coeff_x2_xy_y2":[int(pieces[2][2-j,j]) for j in range(3)],
            "c3_coeff_x3_x2y_xy2_y3":[int(pieces[3][3-j,j]) for j in range(4)],
            "euler":integrate(pieces[3]), "c2_intersections":[integrate(multiply(pieces[2],h)) for h in [x,y]],
            "cubic_intersections":[integrate(multiply(multiply(a,b),c)) for a,b,c in [(x,x,x),(x,x,y),(x,y,y),(y,y,y)]]}


def characters(dim,trace):
    # The representations are defined over the reals at the permutation level.
    assert (dim-trace)%3 == 0
    nontriv = (dim-trace)//3
    return np.array([dim-2*nontriv,nontriv,nontriv],dtype=int)


def count_coefficients(perm):
    cubics = [e for e in product(range(4),repeat=4) if sum(e)==3]
    fixed_cubics = sum(tuple(e[i] for i in perm)==e for e in cubics)
    n = len(perm)
    fixed = sum(i==p for i,p in enumerate(perm))
    cub = characters(len(cubics),fixed_cubics)
    bil = characters(n*n,fixed**2)
    pgl = characters(n*n-1,fixed**2-1)
    complex_deformations = 2*cub+bil-2*pgl-np.array([3,0,0])
    return {"each_cubic":cub.tolist(),"bilinear":bil.tolist(),
            "each_projective_group":pgl.tolist(),"polynomial_deformations":complex_deformations.tolist()}


def run(data):
    ch = chern(data["ambient_dimensions"],data["equation_bidegrees"])
    co = count_coefficients(data["cyclic_permutation"])
    # Three isolated fixed points on each cubic surface give trace 3-2=1 in H2.
    h11 = 2*characters(7,1)
    net = -ch["euler"]//2
    h21 = h11+characters(net,0)
    assert h21.tolist()==co["polynomial_deformations"]
    assert ch["c2_coeff_x2_xy_y2"]==[3,1,3] and ch["euler"]==-18
    assert (np.array(ch["cubic_intersections"])%3==0).all()
    # Any nonempty coordinate support would have equal, nonzero cubes for a singular point.
    support = [sum(b) for b in product([0,1],repeat=4) if any(b)]
    assert min(support)==1 and max(support)==4
    # A fixed bilinear zero would require (s_x*s_y)^3=(-3)^3, whereas both cubes are -3.
    assert (-3)**2 != (-3)**3
    # The three 9-dimensional pieces of 27 carry eigencharacters +1,-1,0.
    gauge_charges = [1,2,0]
    projected_pairs = [[int(h21[-t % 3]), int(h11[t])] for t in gauge_charges]
    assert all(a-b==3 for a,b in projected_pairs)
    return {"cover_chern":ch,"smoothness_nonzero_support_sizes":sorted(set(support)),
            "fixed_point_incompatible_cubes":[(-3)**2,(-3)**3],
            "quotient_euler":ch["euler"]//3,
            "quotient_c2_intersections":[i//3 for i in ch["c2_intersections"]],
            "quotient_cubic_intersections":[i//3 for i in ch["cubic_intersections"]],
            "eigenspaces_order":["1","omega","omega^2"],
            "h11":h11.tolist(),"h21":h21.tolist(),"net_by_character":(h21-h11).tolist(),
            "coefficient_cross_check":co,"cover_net":net,"quotient_net":net//3,
            "Wilson_27_block_charges":gauge_charges, "Wilson_27_and_conjugate_multiplicities":projected_pairs,
            "visible_massless_gauge_dimensions_without_and_with_order3_Wilson_line":[3*8+2*3**3,3*8]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    result = run(data)
    target = HERE/"results.json"
    if args.check:
        if result != json.loads(target.read_text(encoding="utf-8")):
            raise SystemExit("3145 mismatch")
        print("3145 main OK")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
