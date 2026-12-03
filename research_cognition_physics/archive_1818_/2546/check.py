"""Finite SU(2)-scalar exchange and a bounded, explicitly mixed work store."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent


def relative(x,y):
    return x*math.log(x/y)+(1-x)*math.log((1-x)/(1-y))


def entropy(p):
    return -sum(x*math.log(x) for x in p if x)


def finite_unitary(a,b,k,L):
    new_k=k+int(b==0)-int(a==0)
    return (b,a,new_k) if 0<=new_k<=L+1 else (a,b,k)


def rnd(x):
    return round(float(x),11)


def check_case(q,r,L):
    betaJ=math.log(float((1-r)/(3*r)))
    p_source=[q]+[(1-q)/3]*3
    p_bath=[r]+[(1-r)/3]*3
    w=[F(0)]*(L+2)
    b_final=[F(0)]*4
    s_final=[F(0)]*4
    joint=[[F(0)]*3 for _ in range(2)]
    for a,pa in enumerate(p_source):
        for b,pb in enumerate(p_bath):
            for k in range(1,L+1):
                sa,bb,n=finite_unitary(a,b,k,L)
                p=pa*pb/L
                w[n]+=p
                s_final[sa]+=p
                b_final[bb]+=p
                joint[int(a==0)][n-k+1]+=p
    assert s_final==p_bath and b_final==p_source
    plus=joint[0][2]+joint[1][2]
    minus=joint[0][0]+joint[1][0]
    assert plus==(1-q)*r and minus==q*(1-r)
    assert joint[0][0]==0 and joint[1][2]==0
    mean=sum(k*p for k,p in enumerate(w))-F(L+1,2)
    assert mean==r-q
    h=entropy(w)-math.log(L)
    df=betaJ*float(mean)-h
    d1=relative(float(q),.25)-relative(float(r),.25)
    d2=betaJ*float(mean)+relative(float(q),float(r))
    assert abs(d1-d2)<1e-12
    assert -1e-11<=h<=math.log1p(2/L)+1e-12
    return {
        "incoming_singlet":str(q),"positive_shift_probability":str(plus),
        "negative_shift_probability":str(minus),"positive_over_negative_shifts":str(plus/minus),
        "mean_battery_energy_over_J":str(mean),"battery_entropy_increase_nats":rnd(h),
        "beta_battery_free_energy_increase":rnd(df),"simple_guaranteed_lower_bound":rnd(betaJ*float(mean)-math.log1p(2/L)),
        "incoming_two_spin_rotation_invariant_free_energy_in_kT":rnd(relative(float(q),.25)),
        "final_bath_departure_from_equilibrium_in_kT":rnd(relative(float(q),float(r))),
        "two_endpoint_flag_rows_split_then_same_and_shift_columns_minus_zero_plus":
            [[str(x) for x in row] for row in joint],"B_with_old_purification_fidelity_after_discarding_ladder":rnd(q*q+(1-q)**2)
    }


def run(data):
    L=data["work_initial_uniform_levels"]
    for a in range(4):
        for b in range(4):
            for n in range(L+2):
                sa,bb,nk=finite_unitary(a,b,n,L)
                assert n+(b==0)==nk+(bb==0)
                assert finite_unitary(sa,bb,nk,L)==(a,b,n)
    r=F(data["thermal_singlet_fraction"])
    return {"round":2546,"dimension_of_complete_permutation":16*(L+2),
            "initial_bath_excited_fraction":str(r),
            "final_source_invariant_free_energy_in_kT":rnd(relative(float(r),.25)),
            "cases":[check_case(F(q),r,L) for q in data["singlet_fraction_after_two_qualified_events"]]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig")))
    body=(json.dumps(result,ensure_ascii=False,indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8-sig"))!=result:
            raise SystemExit("2546 mismatch")
    else:
        path.write_bytes(body)
    print("2546",hashlib.sha256(body).hexdigest()[:12])
