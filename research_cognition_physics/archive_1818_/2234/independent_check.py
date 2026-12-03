"""Two visits to a controlled exchange of the real 2231 thermal modules."""
import argparse
import json
import math
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path

HERE=Path(__file__).resolve().parent
OLD=json.loads((HERE.parent/"2225/inputs.json").read_bytes())
THERM=json.loads((HERE.parent/"2231/inputs.json").read_bytes())
ROT=json.loads((HERE.parent/"2227/inputs.json").read_bytes())
D=THERM["gap_steps"]
W=THERM["all_histories_start_j_work_radiation"][1]
ANGLE=math.pi*F(*THERM["calibration_angle_pi_units"])
TOP=OLD["radiation_top"]
ACTIVE=(TOP+1)//(2*D)*(2*D)


def weights(top,ratio):
    w=[F(*ratio)**h for h in range(top+1)]
    return [p/sum(w) for p in w]


def one(root,h):
    j=ROT["recoil_steps_for_early_and_late"][root]
    first_w=W-(3,5)[root]-j*j
    resonant=(h%(2*D)<D)==(root==0)
    branches=[(j,h,1.)]
    if resonant:
        altered=(1,-2)[root]
        branches=[(j,h,math.cos(ANGLE)),
                  (altered,h+j*j-altered**2,-1j*math.sin(ANGLE))]
    outputs={}
    for middle,f,amplitude in branches:
        end=middle+ROT["recoil_steps_for_early_and_late"][1-root]
        bank=first_w-(5,3)[root]-(end**2-middle**2)
        assert 0<=bank<=OLD["work_top"] and end*end+bank+f==W-8+h
        outputs[end,bank,f]=amplitude
    return outputs


def two(x,y):
    return {(i,j):a*b for i,a in x.items() for j,b in y.items()}


def swap(col):
    return {(j,i):value for (i,j),value in col.items()}


def add(x,y,factor):
    return {k:(x.get(k,0)+factor*y.get(k,0))/2 for k in x.keys()|y.keys()}


def dot(x,y):
    return sum(complex(a).conjugate()*y.get(k,0) for k,a in x.items())


def heat(out):
    j,w,_=out
    return W-8-w-j*j


def clean(x):
    return round(float(x),12)+0.


def run():
    assert W==11 and D==3
    thermal=weights(TOP,OLD["gibbs_ratio_radiation"])
    active=sum(thermal[:ACTIVE])
    p=[float(x/active) for x in thermal[:ACTIVE]]
    mu=sum(x*x for x in p)
    counts=defaultdict(float)
    two_time=defaultdict(float)
    last_only=defaultdict(complex)
    old_amplitude=0j
    outcomes=[[one(s,h) for h in range(ACTIVE)] for s in (0,1)]
    for h,ph in enumerate(p):
        for k,pk in enumerate(p):
            weight=ph*pk
            a=two(outcomes[0][h],outcomes[1][k])
            b=two(outcomes[1][h],outcomes[0][k])
            # Compare both complete columns, including nonidentical incident thermal levels.
            swapped_a=swap(two(outcomes[0][k],outcomes[1][h]))
            swapped_b=swap(two(outcomes[1][k],outcomes[0][h]))
            assert swapped_a==b and swapped_b==a
            old_amplitude+=weight*dot(a,b)
            for sign in (-1,1):
                a_flag=add(a,swapped_a,sign)
                b_flag=add(b,swapped_b,sign)
                for out,amplitude in a_flag.items():
                    assert abs(amplitude-sign*b_flag[out]) < 1e-13
                    q=tuple(sorted(heat(part) for part in out))
                    counts[q]+=weight*abs(amplitude)**2
                    two_time[sign,sum(q)]+=weight*abs(amplitude)**2
                last_a=add(a,swap(a),sign)
                last_b=add(b,swap(b),sign)
                last_only[sign]+=weight*dot(last_a,last_b)

    c=math.cos(ANGLE)
    a=2*F(125,504)
    b=2*F(64,504)
    analytical={(0,0):(1-a)*(1-b),(0,3):a*(1-b),
                (-3,0):(1-a)*b,(-3,3):a*b}
    assert all(abs(counts[k]-v)<1e-12 for k,v in analytical.items())
    assert abs(old_amplitude-c*c)<1e-12
    for sign in (-1,1):
        assert abs(sum(v for (f,_),v in two_time.items() if f==sign)-(1+sign*c*c)/2)<1e-12
        assert abs(last_only[sign]-(c*c+sign*mu)/2)<1e-12
    ready=(F(1,3)*F(1,2)*weights(OLD["work_top"],OLD["gibbs_ratio_work"])[W]*thermal[0]*active)**2
    full_named=(1+analytical[0,0])/2
    return {"active_thermal_purity":clean(mu),"single_original_module_overlap":clean(c),
            "two_modules_no_eraser_Bell":clean((1+c*c)/2),
            "two_modules_final_swap_only_best_phase_Bell":clean((1+sum(map(abs,last_only.values())))/2),
            "two_modules_always_follow_final_swap_without_initial_swap_Bell":clean((1+mu)/2),
            "both_swaps_corrected_Bell":1,
            "heat_unordered_given_prepared":{"%+d,%+d"%key:clean(val) for key,val in sorted(counts.items())},
            "two_time_flag_and_sum_heat":{"%+d,%+d"%key:clean(val) for key,val in sorted(two_time.items())},
            "preexisting_ordered_signed_heat_receipts_best_Bell":clean(full_named),
            "harvestable_quanta_mean_with_two_empty_cells":clean(2-a-b),
            "all_attempts_two_independent_exact_stocks_two_singlet_assets_both_baths_active":format(float(ready),".12g"),
            "all_attempts_with_two_old_ordered_heat_receipts_and_Bell":format(float(ready*full_named),".12g")}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=run()
    if parser.parse_args().check:
        assert result==json.loads((HERE/"independent_results.json").read_bytes())
        print("2234 independent: thermal columns, conserved two-time exchange and named receipts verified.")
    else:
        print(json.dumps(result,indent=2))
