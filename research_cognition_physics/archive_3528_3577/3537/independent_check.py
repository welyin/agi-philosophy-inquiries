"""Sphere index divisibility, four-dimensional anomalies and family selection rules."""
import argparse
import itertools
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT/"independent_inputs.json").read_bytes())


def run():
    states = CFG["multiplets"]
    families = CFG["target_families"]
    tests = []
    for N in (1, 2, 3):
        factor = [N*s[3] for s in states]
        tests.append({"N":N,"failed": [s[0] for s,n in zip(states,factor)
                                        if n == 0 or families % abs(n)]})
    weak_anomalies = sorted({3*a+b for a,b in itertools.product((-1,1), repeat=2)})
    parents = {}
    anomalies = {k:0 for k in ("gravX","X3","X2Y","XY2","color2X","weak2X","rot2X",
                                "rot2Y","Y3","gravY","color2Y","weak2Y","color3")}
    six_y4 = 0
    su2_doublets = 0
    for name,color,weak,y,x in states:
        n = families//x  # oriented six-dimensional chiral copies; N=1
        assert n*x == families
        mult = abs(color)*weak
        dimrot = abs(x)
        j = Fraction(dimrot-1,2)
        two_rot_index = 2*j*(j+1)*dimrot/3
        parents[name] = {"signed_six_dimensional_parents":n,"rotation_spin":str(j)}
        trace = families * mult
        anomalies["gravX"] += trace*x
        anomalies["X3"] += trace*x**3
        anomalies["X2Y"] += trace*x*x*y
        anomalies["XY2"] += trace*x*y*y
        anomalies["color2X"] += families*(abs(color)==3)*weak*x
        anomalies["weak2X"] += families*(weak==2)*abs(color)*x
        anomalies["rot2X"] += abs(n)*mult*two_rot_index*x
        anomalies["rot2Y"] += abs(n)*mult*two_rot_index*y
        anomalies["Y3"] += trace*y**3
        anomalies["gravY"] += trace*y
        anomalies["color2Y"] += families*(abs(color)==3)*weak*y
        anomalies["weak2Y"] += families*(weak==2)*abs(color)*y
        anomalies["color3"] += families*weak*((color==3)-(color==-3))
        six_y4 += n*mult*y**4
        if weak == 2:
            su2_doublets += families * abs(color)
    assert all(v==0 for v in anomalies.values())
    assert six_y4 != 0 and su2_doublets % 2 == 0

    # With a spectator rotation-singlet Higgs, triplet-to-triplet Yukawa maps
    # commute with the three real rotation generators in a Cartesian triplet basis.
    triplet = []
    for i,j in ((1,2),(2,0),(0,1)):
        mat = np.zeros((3,3))
        mat[i,j],mat[j,i] = 1,-1
        triplet.append(mat)
    eye = np.eye(9)
    constraints = np.vstack([np.column_stack([(S @ row.reshape(3,3) -
                        row.reshape(3,3) @ S).ravel() for row in eye]) for S in triplet])
    sv = np.linalg.svd(constraints,compute_uv=False)
    assert sum(sv > 1e-10)==8
    return {"pure_hypercharge_failures":tests,"one_parent_mixed_weak_X_per_family":weak_anomalies,
            "BminusL_parents_and_reps":parents,"4d_local_anomalies":{k:int(v) for k,v in anomalies.items()},
            "weak_left_doublets":su2_doublets,"6d_signed_trace_y4":six_y4,
            "triplet_invariant_Yukawa_dimension":int(sum(sv<=1e-10)),
            "quark_singlet_Yukawa_dimension":9}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=run()
    dest=ROOT/"independent_results.json"
    if parser.parse_args().check:
        assert result==json.loads(dest.read_bytes())
        print("3537 flux divisibility, mixed anomalies and mass degeneracy checked")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
