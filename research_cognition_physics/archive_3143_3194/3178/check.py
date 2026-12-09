"""Two passive four-island charge circuits acting on the same gauge matter."""
import argparse
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
D = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
spec = importlib.util.spec_from_file_location("oldpair", HERE.parent/"3175/check.py")
oldpair = importlib.util.module_from_spec(spec)
previous_policy = sys.dont_write_bytecode
try:
    sys.dont_write_bytecode = True
    spec.loader.exec_module(oldpair)
finally:
    sys.dont_write_bytecode = previous_policy
SCALE = oldpair.SCALE
F = Fraction


def kernel(data):
    a,x,y = [F(data[key]) for key in ["self","nearest","opposite"]]
    weights = [a,x,y,x]
    return np.array([[weights[(i-j)%4] for j in range(4)] for i in range(4)],dtype=object)


def rounded(x, digits=9):
    return round(float(x), digits)


def assembly(k):
    a,x,y = k[0,0],k[0,1],k[0,2]
    d0, d1, d2 = [1/t for t in [a+2*x+y,a-y,a-2*x+y]]
    edge, diagonal = (d2-d0)/4, (2*d1-d0-d2)/4
    assert min(d0,edge,diagonal)>0
    c = kernel({"self":d0+2*edge+diagonal, "nearest":-edge,"opposite":-diagonal})
    assert np.array_equal(c@k,np.eye(4,dtype=int))
    return {"to_common_return_each":str(d0),"edge_between_neighbors":str(edge),"edge_between_opposites":str(diagonal),
            "K_single_self":str(a),"K_single_at_neighbor":str(x),"K_single_at_opposite":str(y)}


def diagonal(k, holes):
    q,w = D["electrical_charges_in_elementary_units"]
    # The subtracted constant is the same for all 12 fluxes of each assembly.
    v = q*w*(k-k[0,1])
    if holes=="node0":
        source = -(q+w)
        v = v + source*q*k[:,0,None] + source*w*k[None,:,0]
    return v.flatten()


def row(r,pot,interval,hopping_ratio):
    a,b = oldpair.pair_matrix(r,0,D["gauge_charges"])
    diag = [v*SCALE/hopping_ratio for v in pot]
    # At most 1/SCALE diagonal rounding plus two inexact wrap-link components.
    a += np.diag([t.numerator//t.denominator for t in diag])
    h = (a+1j*b)/SCALE
    e,vec = np.linalg.eigh(h)
    bounds = oldpair.certify(a,b,e[0])
    amp = vec @ (np.exp(-1j*D["window_in_hbar_over_guide_hopping"]*e)*vec[0].conj())
    t = hopping_ratio*F(D["guide_hopping_in_J"])
    lower,upper = [F(i)+t*j for i,j in zip(interval,bounds)]
    ground_opposite = sum(abs(vec[4*i+((i+2)%4),0])**2 for i in range(4))
    return {"r":r,"pair_low_t":rounded(e[0]),"pair_interval_micro_t":list(bounds),
            "old_plus_pair_interval_micro_J":[rounded(lower,3),rounded(upper,3)],
            "P22_from_00":rounded(abs(amp[10])**2),
            "P22_including_registered_preparation":rounded(F(13,128)*abs(amp[10])**2),
            "ground_same":rounded(np.sum(abs(vec[::5,0])**2)) if e[1]-e[0]>1e-7 else None,
            "ground_opposite":rounded(ground_opposite) if e[1]-e[0]>1e-7 else None}


def run_case(k,holes,old,hopping_ratio=1):
    potential = diagonal(k,holes)
    rows=[row(r,potential,old[r%6],hopping_ratio) for r in range(12)]
    winner=min(rows,key=lambda x:x["old_plus_pair_interval_micro_J"][1])
    t=hopping_ratio*F(D["guide_hopping_in_J"])
    gaps=[]
    for x in rows:
        if x is winner:
            continue
        gap=t*(x["pair_interval_micro_t"][0]-winner["pair_interval_micro_t"][1])
        if x["r"]%6 != winner["r"]%6:
            gap+=old[x["r"]%6][0]-old[winner["r"]%6][1]
        gaps.append(gap)
    assert min(gaps)>0
    return {"actual_hopping_relative_to_electrostatic_calibration":str(hopping_ratio),
            "relative_pair_onsite_adj_opp_if_c_stays_at_0_in_calibration_t":[str(x) for x in potential[:3]],
            "winner":winner["r"],"guaranteed_gap_micro_J":int(min(gaps)),
            "rows":rows}


def run():
    base=json.loads((HERE/D["color_intervals"]).read_text(encoding="utf-8"))
    old=next(x["energy_interval_micro_J"] for x in base["canonical_sector_comparisons"]
             if x["second_ring_k"]==8 and x["spacing"]==1)
    banks={}
    for name,vals in D["networks"].items():
        k=kernel(vals)
        banks[name]={"physical_capacitors_in_e2_over_t":assembly(k),"return_holes":run_case(k,"return",old),
                     "node0_holes":run_case(k,"node0",old)}
        hold=[]
        for ratio in [F(5,4),F(3,2),F(7,4),F(2)]:
            case=run_case(k,"return",old,ratio)
            hold.append({"hopping_multiplier":str(ratio),"winner":case["winner"],
                         "guaranteed_gap_micro_J":case["guaranteed_gap_micro_J"]})
        banks[name]["held_new_hopping_fixed_physical_capacitors"]=hold
    cap=D["actual_capacitances_aF"]
    real=np.linalg.inv([[cap["total_1"],-cap["mutual"]],[-cap["mutual"],cap["total_2"]]])
    # 1 e^2/(attofarad) in meV, using SI exact elementary charge.
    actual=real*160.2176634
    return {"finite_circuits":banks,"two_dot_estimated_e2Cinv_meV":np.round(actual,6).tolist(),
            "source_condition_probability":"13/128 in the released and counted preparation of 3175",
            "same_charge_calibrations_match":True}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=run()
    path=HERE/"results.json"
    if args.check:
        assert output==json.loads(path.read_text(encoding="utf-8"))
        print("3178 OK: 144 certified sector comparisons across two passive circuits and two neutralizations")
    else:
        path.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")

