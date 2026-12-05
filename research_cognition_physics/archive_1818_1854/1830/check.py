"""Two-sided reconstruction, independent areal receiver counts and late challenges."""

import argparse
from fractions import Fraction as F
from itertools import combinations, product
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE/"inputs.json").read_bytes())
OLD = runpy.run_path(str(HERE/SPEC["source_survey"]))
MENU = SPEC["independent_area_menu"]
US = list(map(F,SPEC["held_out_BC_fractions"]))
ETA = float(F(SPEC["squared_edge_reading_error"]))


def weights(t):
    return [(1-t)**2, 2*t*(1-t), t*t]


def solve3(matrix, rhs):
    a=[row[:]+[F(b)] for row,b in zip(matrix,rhs)]
    for i in range(3):
        pivot=next(j for j in range(i,3) if a[j][i])
        a[i],a[pivot]=a[pivot],a[i]
        scale=a[i][i]
        a[i]=[v/scale for v in a[i]]
        for j in range(3):
            if j!=i:
                a[j]=[v-a[j][i]*w for v,w in zip(a[j],a[i])]
    return [row[-1] for row in a]


def verify_heldout_bound():
    cases=0
    for triple in combinations(US,3):
        for signs in product((-1,1),repeat=3):
            xx,xy,yy=solve3([weights(t) for t in triple],signs)
            for sign in (-1,1):
                # Sylvester's criterion gives -80 I < D < 80 I.
                a=80+sign*xx
                assert a>0 and a*(80+sign*yy)>xy*xy
            cases+=1
    return cases


def receiver_count(metric):
    # The clock is used only as inside/outside at the given radius. An
    # unknown single-reading error is included in the area brackets.
    step = float(F(MENU["mesh_step"]))
    radius = float(F(MENU["range_radius"]))
    err = float(F(MENU["range_error"]))
    lower,upper=MENU["certified_min_eigenvalue"],MENU["certified_max_eigenvalue"]
    eigen=np.linalg.eigvalsh(metric)
    assert eigen[0]>=lower-1e-12 and eigen[-1]<=upper+1e-12
    pad = math.sqrt(upper/2)*step+err
    assert (radius+pad)/math.sqrt(lower) < 1/(3*math.sqrt(2))
    extent=math.ceil((radius+pad)/(step*math.sqrt(lower)))+1
    i,j=np.ogrid[-extent:extent+1,-extent:extent+1]
    r2=(metric[0,0]*i*i+2*metric[0,1]*i*j+metric[1,1]*j*j)*step**2
    # Quantized round trip, with the same time unit and clock tick as R1828.
    # The 1/8 round-trip delay is an integer number of ticks.
    tick=OLD["SPEC"]["clock_tick"]
    assert tick/4 <= err
    distances=np.rint(2*np.sqrt(r2)/tick)*tick/2
    count=int(np.count_nonzero(distances<=radius))
    bracket=tuple(math.pi*(radius+sgn*pad)**2/(count*step**2) for sgn in (-1,1))
    assert bracket[0]<=math.sqrt(np.linalg.det(metric))<=bracket[1]
    return count,bracket


def audit(metric, second_station=False):
    # The source survey operates on actual Euclidean chart lifts independently
    # for each face. Direct length calculations are used only to test the audit.
    chart=np.array([[0,0],[1,0],[0,1]]+[[float(1-u),float(u)] for u in US])
    points=chart @ np.linalg.cholesky(metric)
    if second_station:
        points=points @ np.array([[0,-1],[1,0]]) + [7,-5]
        reverse=OLD["clock_survey"](points[::-1])
        n=len(points)-1
        readings={(n-j,n-i):value for (i,j),value in reverse.items()}
    else:
        readings=OLD["clock_survey"](points)
    true=OLD["survey"](points)
    assert max(abs(readings[k]-v) for k,v in true.items())<=ETA
    s,t,u=[readings[key] for key in [(0,1),(0,2),(1,2)]]
    x,y=(s-t)/2,(s+t-u)/2
    count,bracket=receiver_count(metric)
    a=sum(bracket)/2
    traceless=np.array([[x,y],[y,-x]])
    recovered=np.linalg.norm([a,x,y])*np.eye(2)+traceless
    e=1.5*ETA
    budget=math.hypot((bracket[1]-bracket[0])/2,e)+e
    assert np.linalg.norm(recovered-metric,2)<=budget
    withheld=[]
    for j,pos in enumerate(chart[3:],3):
        prediction=pos @ recovered @ pos
        assert abs(prediction-readings[0,j])<=budget*(pos@pos)+ETA
        withheld.append(round(readings[0,j],8))
    return {
        "independent_area_receiver_count":count,
        "determinant_square_root_bracket":[round(bracket[0]-1e-8,8),round(bracket[1]+1e-8,8)],
        "two_clock_contrasts":[round(x,8),round(y,8)],
        "one_side_matrix_error_budget":round(budget+1e-8,8),
        "withheld_squared_echoes":withheld
    }


def run():
    fair=json.loads((HERE/SPEC["fair_seven"]).read_bytes())
    assert fair["block_acceptance"]=="7/8" and len(US)==7
    old_points=np.array(OLD["SPEC"]["survey_vertices"])[SPEC["original_face_vertices"]]
    edges=old_points[1:]-old_points[0]
    native=edges @ edges.T
    scenarios=[[[F(v) for v in row] for row in g] for g in SPEC["same_area_competitors"]]
    diff=np.array(scenarios[0],dtype=object)-np.array(scenarios[1],dtype=object)
    deltas=[sum(a*b for a,b in zip(weights(u),(diff[0,0],diff[0,1],diff[1,1]))) for u in US]
    for metric in scenarios:
        assert metric[0][0]*metric[1][1]-metric[0][1]**2==12
    assert [US[i] for i,d in enumerate(deltas) if d==0]==[F(1,4),F(3,4)]
    pair=[audit(np.array(g,dtype=float), bool(i)) for i,g in enumerate(scenarios)]
    original=audit(native)
    other=audit(native,True)
    assert other==original
    # Retain both independent classical records and hand the copy to the peer.
    def record(data, sender):
        contrast=[int(round(v*10**8))+2**40 for v in data["two_clock_contrasts"]]
        return [1830,sender,0,1,2,data["independent_area_receiver_count"],*contrast]
    local=[record(original,1),record(other,2)]
    retained=[row[:] for row in local]
    outgoing=[[empty^word for empty,word in zip([0]*len(row),row)] for row in local]
    incoming=outgoing[::-1]
    assert incoming==retained[::-1] and local==retained
    return {
        "old_physical_face_two_independent_copies":original,
        "unequal_same_area_left_and_right":pair,
        "differences_on_seven_late_directions":list(map(str,deltas)),
        "exact_max_unnoticed_single_chance":"2/7",
        "exact_max_unnoticed_three_independent_challenges":"8/343",
        "finite_error_interpolation_extreme_cases":verify_heldout_bound(),
        "finite_noise_three_distinct_paths_operator_bound":80,
        "no_common_quantum_shape_measurement_assumed":True
    }


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    out=run()
    payload=(json.dumps(out,indent=2,ensure_ascii=False)+"\n").encode()
    dest=HERE/"results.json"
    if args.check:
        if json.loads(dest.read_bytes())!=out:
            raise SystemExit("1830 results differ")
    else:
        with dest.open("xb") as handle:
            handle.write(payload)
    print("1830 PASS",hashlib.sha256(payload).hexdigest()[:12])
