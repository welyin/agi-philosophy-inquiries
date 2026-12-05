"""Two complementary dipole addresses on an inhomogeneous one-dimensional material."""
from fractions import Fraction as F
import argparse
import hashlib
import json
import math
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent


def moments(x, lower, upper):
    return [
        ((upper[j+1]-lower[j], upper[j+1]*x[j+1]-lower[j]*x[j]),
         (upper[j]-lower[j+1], upper[j]*x[j]-lower[j+1]*x[j+1]))
        for j in range(len(x)-1)
    ]


def pair_ready(row):
    pos, neg = row
    return tuple(a+b for a,b in zip(pos,neg)) == (0,0)


def do_tests():
    x = [F(6*j,3+j) for j in range(7)]
    g = [F(3+j) for j in range(7)]
    ideal = moments(x,g,g)
    assert len(set(ideal)) == 1 and ideal[0] == ((1,6),(-1,-6))
    assert all(pair_ready(row) for row in ideal)
    second = [g[j+1]*x[j+1]**2 - g[j]*x[j]**2 for j in range(len(x)-1)]
    for j in range(len(second)-1):
        assert second[j+1]-second[j] == (x[j+2]-x[j])*g[j]*(x[j+1]-x[j]) > 0
    tidal = second[4]-second[3]
    assert tidal == F(27,14)
    # Test sufficiency of the finite classification for multiple rational parameters.
    count = 0
    for g0,H,D,x0 in product((F(2),F(5)),(F(-1,5),F(0),F(1,3)),(F(2),F(5)),(F(0),F(1,3))):
        gaps = [g0+j*H for j in range(7)]
        coords = [(g0*x0+j*D)/gj for j,gj in enumerate(gaps)]
        assert min(gaps)>0 and all(a<b for a,b in zip(coords,coords[1:]))
        assert all(row == ((H,D),(-H,-D)) for row in moments(coords,gaps,gaps))
        count += 1
    bad_x = x[:]
    bad_x[4] += F(1,20)
    bad = moments(bad_x,g,g)
    assert all(pair_ready(row) for row in bad)
    assert all(r[0][0] == 1 for r in bad)
    mismatch = bad[3][0][1] - bad[4][0][1]
    assert mismatch == F(7,10)
    # A finite set of position and energy tables (including uneven geometries).
    # In each, direct task constraints and the affine classification must agree.
    passed = 0
    examined = 0
    for a in product((1,2,3),repeat=3):
        for b in product((1,2,3),repeat=3):
            for third in (F(3,2),F(2),F(3)):
                coords=[F(0),F(1),third]
                rows=moments(coords,a,b)
                direct=(rows[0] == rows[1] and pair_ready(rows[0]))
                affine=(a == b and a[0]+a[2] == 2*a[1]
                        and a[0]*coords[0]+a[2]*coords[2] == 2*a[1]*coords[1])
                assert direct == affine
                examined += 1
                passed += int(direct)
    # Positions, energies, and readout reference are fixed before the partner test.
    k = float(mismatch)
    sigma = 0.4
    prob = 0.5
    visibility = math.exp(-0.5*k*k*sigma*sigma)
    second = math.exp(-2*k*k*sigma*sigma)
    fidelity = (1-prob)**2+2*prob*(1-prob)*visibility+prob**2*(1+second)/2
    return {"ideal_positions":list(map(str,x)),"ideal_site_gaps":list(map(str,g)),
            "positive_code_energy_moment":["1","6"],"negative_code_energy_moment":["-1","-6"],
            "pair_preparation_neutral_after_layout_defect":True, "defect_moment_difference":str(mismatch),
            "fixed_marker_half_gate_partner_fidelity":float(f"{fidelity:.9g}"),
            "adjacent_second_moment_difference":str(tidal),"finite_parametric_families_checked":count,"small_tables_checked":examined,
            "small_tables_satisfying_task":passed}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    out=do_tests()
    raw=json.dumps(out,indent=2)+"\n"
    if parser.parse_args().check:
        assert json.loads((HERE/"independent_results.json").read_text(encoding="utf8"))==out
        print("2516 independent "+hashlib.sha256(raw.encode()).hexdigest()[:12])
    else:
        (HERE/"independent_results.json").write_text(raw,encoding="utf8")
