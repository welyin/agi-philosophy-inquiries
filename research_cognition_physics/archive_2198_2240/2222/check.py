"""Exact two-charge constraints from printed isotope accelerations, using rational arithmetic."""
import argparse
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "inputs.json").read_bytes())
REC = DATA["records"]
MASS = DATA["masses_u"]


def add(x, y):
    return tuple(a + b for a, b in zip(x, y))


def scale(c, x):
    return tuple(c*a for a in x)


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def det(x, y):
    return x[0]*y[1] - y[0]*x[1]


def solve(x, c, y, d):
    area = det(x, y)
    return ((c*y[1] - d*x[1])/area, (d*x[0] - c*y[0])/area)


def coords(isotope, mass_sign=0):
    A, Z, m, u = MASS[isotope]
    return (F(A)/(F(m)+mass_sign*F(u)), F(Z)/(F(m)+mass_sign*F(u)))


def constraint(pair, eta):
    first, second = map(coords, pair)
    return add(scale(1-eta/2, first), scale(-1-eta/2, second))


def record(name):
    r = REC[name]
    return r["pair"], F(r["eta"]), sum(map(F, r["width_terms"]))


def eta_for(pair, x, signs=(0,0)):
    i, j = pair
    ai = 1 + dot(x, coords(i, signs[0]))
    aj = 1 + dot(x, coords(j, signs[1]))
    assert ai > 0 and aj > 0
    return 2*(ai-aj)/(ai+aj)


def row_error(pair, e):
    # Bound both coordinate coefficients of the strip separately using mass intervals.
    terms = []
    for isotope, factor in zip(pair, (1-e/2, 1+e/2)):
        upper = coords(isotope, -1)
        center = coords(isotope)
        terms.append(scale(abs(factor), add(upper, scale(-1, center))))
    return add(*terms)


def boundaries(names, quadrant, uncertain):
    lines = []
    for name in names:
        pair, center, width = record(name)
        for sgn in (-1, 1):
            e = center + sgn*width
            row = scale(sgn, constraint(pair, e))
            # For every true mass the feasible set lies inside this enlarged half-plane.
            if uncertain:
                error = row_error(pair, e)
                row = tuple(h-q*err for h,q,err in zip(row, quadrant, error))
            lines.append((row, sgn*e))
    lines += [((-quadrant[0], F(0)), F(0)), ((F(0), -quadrant[1]), F(0))]
    return lines


def corners(lines):
    pts = set()
    for (a,c), (b,d) in itertools.combinations(lines, 2):
        if det(a,b):
            pt = solve(a,c,b,d)
            if all(dot(row, pt) <= rhs for row, rhs in lines):
                pts.add(pt)
    if pts:
        # A nonzero extreme ray of a planar recession cone is tangent to a boundary.
        for (a,b), _ in lines:
            for sign in (-1,1):
                ray = (sign*b,-sign*a)
                assert any(dot(row,ray)>0 for row,_ in lines)
    return pts


def extrema(values):
    seq = list(values)
    return [min(seq), max(seq)]


def bounds(names, uncertain=False):
    pts = set()
    for quadrant in itertools.product((-1,1), repeat=2):
        pts |= corners(boundaries(names, quadrant, uncertain))
    assert pts
    target_signs = list(itertools.product((-1,1), repeat=2)) if uncertain else [(0,0)]
    for x in pts:
        assert all(1+dot(x,coords(iso,s))>0 for iso in MASS for s in (-1,1))
    def interval(pair):
        return extrema(eta_for(pair,x,s) for x in pts for s in target_signs)
    return {"coefficient_B":extrema(x[0] for x in pts), "coefficient_Z":extrema(x[1] for x in pts),
            "heldout_Rb87_minus_K39":interval(REC["KR"]["pair"]),
            "Si29_minus_Si28":interval(DATA["silicon_target"])}


def run():
    rb, r, _ = record("Rb")
    sr, s, _ = record("Sr")
    kr, k, kw = record("KR")
    si = DATA["silicon_target"]
    x = solve(constraint(rb,r), r, constraint(sr,s), s)
    trial = F(DATA["challenge_Sr"])
    chall = solve(constraint(rb,r),r,constraint(sr,trial),trial)
    assert eta_for(rb,x)==r and eta_for(sr,x)==s
    pair_k = eta_for(kr,chall)
    assert pair_k > k+kw
    rows = [constraint(pair,F(0)) for pair in (rb,sr)]
    area = det(*rows)
    length2 = sum(dot(row,row) for row in rows)
    largest2 = (float(length2) + math.sqrt(float(length2**2-4*area**2)))/2
    # A conserved silicon-family count on the three specified capture reactions.
    # Every Rb, Sr and K atom has zero such count. Start with ordinary fall.
    excess_force = F(1,1000)
    si_response = [1+excess_force/F(MASS[iso][2]) for iso in si]
    family_eta = 2*(si_response[0]-si_response[1])/sum(si_response)
    assert abs(family_eta)>F(1,1000000)
    def factors(pair):
        v = constraint(pair,F(0))
        return [det(v,rows[1])/area,det(rows[0],v)/area]
    return {"linearized_at_zero":{"Rb_Sr_determinant":area,"condition_number_2":largest2/abs(float(area)),
                                  "KR_weights_of_Rb_and_Sr":factors(kr), "Si_weights":factors(si)},
            "nominal_central":{"B_Z":list(x),"heldout_KR":eta_for(kr,x),"Si":eta_for(si,x)},
            "training_nominal_mass":bounds(("Rb","Sr")), "all_three_nominal_mass":bounds(("Rb","Sr","KR")),
            "training_mass_outer":bounds(("Rb","Sr"),True),"all_three_mass_outer":bounds(("Rb","Sr","KR"),True),
            "rejected_candidate":{"B_Z":list(chall),"Rb":r,"Sr":trial,"KR":pair_k,
                                  "KR_above_published_box":pair_k-(k+kw)},
            "unseen_Si_family_force_in_u_times_g":excess_force,
            "all_other_atoms_ordinary_extra_Si_eta":family_eta,
            "actual_KR_published_box":[k-kw,k+kw]}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    return float(format(float(x),".12g"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=clean(run())
    if parser.parse_args().check:
        assert result==json.loads((HERE/"results.json").read_bytes())
        print("2222 verified three positive-force isotope strips, holdout and silicon prediction.")
    else:
        print(json.dumps(result,indent=2))
