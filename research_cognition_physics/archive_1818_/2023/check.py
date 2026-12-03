"""Blindly route two actual complementary work stocks; joint signatures and finite clocks."""
import argparse
from decimal import Decimal
from fractions import Fraction as F
import hashlib
from itertools import combinations, product
import json
from math import asin, ceil, cos, log, pi, sin, sqrt
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
C=json.loads((HERE/"inputs.json").read_bytes())
def read(key):
    return json.loads((HERE/C[key]).read_bytes())


def close(a,b):
    np.testing.assert_allclose(a,b,atol=4e-13,rtol=0)


def material():
    old=runpy.run_path(str(HERE/C["terminal_reader"]))
    code=runpy.run_path(str(HERE/C["finite_prefix"]))
    cfg=read("finite_parameters")
    old["verify_cells"]()
    q,pay,_,mixed=old["sources"]()
    close(np.linalg.norm(pay)**2,q**2)
    proj=old["P"]
    k=code["physical_channels"](proj,cfg["intraword_phase_radians"])
    seed=np.array(cfg["hidden_initial_state"],complex)
    initial=np.kron(mixed,np.outer(seed,seed.conj()))
    d,m=9,len(seed)
    records={}
    for u,s in product(proj,repeat=2):
        prior=np.trace((k[u]@initial@k[u].conj().T).reshape(d,m,d,m),axis1=0,axis2=2)
        block=k[s].reshape(d,m,d,m)
        amp=np.einsum("aman->mn",block)/d
        clicks=q**2*np.trace(amp@prior@amp.conj().T).real
        tags=np.trace(k[s]@np.kron(mixed,prior)@k[s].conj().T).real
        iu,isg=[1 if b=="plus" else -1 for b in (u,s)]
        p_u,p_s=[F(2,3) if j==1 else F(1,3) for j in (iu,isg)]
        close(tags,float(p_u*p_s))
        assert list(old["meter"](s,True)) == ([2,0] if isg==1 else [0,2])
        if iu!=isg:
            close(clicks,q**2*float(p_u*p_s**2))
        records[(iu,isg)]=(p_u*p_s,p_u*p_s**2*F(9,64),clicks)
    base=read("finite_checks")["slots"][1]
    for s in proj:
        v=1 if s=="plus" else -1
        close(sum(row[2] for (u,j),row in records.items() if j==v)*q**2,
              base["raw_terminal_returns_per_two_ready_roots"][s])
    return records


def distribution(records,source,eta,actual):
    rows=[]
    for (u,s),(tags,ideal,real) in records.items():
        for g,r,y in product((0,1),(-1,1),(-1,1)):
            target=s if source=="final" else u
            p_hit=real if actual else ideal
            upstream=p_hit if g else tags-p_hit
            rows.append(((u,s,g,r,y),upstream*(1+y*eta*r*target)/4))
    return rows


def moment(rows,fn):
    return sum(prob*fn(*word) for word,prob in rows)


def margins(rows,cols):
    marg={}
    for word,p in rows:
        idx=tuple(word[i] for i in cols)
        marg[idx]=marg.get(idx,0)+p
    return marg


def measure(rows):
    g=moment(rows,lambda u,s,g,r,y:g)
    d=moment(rows,lambda u,s,g,r,y:r*(s-u)*y)
    dg=moment(rows,lambda u,s,g,r,y:r*(s-u)*y*g)
    h=moment(rows,lambda u,s,g,r,y:g*int(u!=s))
    blind=moment(rows,lambda u,s,g,r,y:g*r*y)/g-moment(rows,lambda u,s,g,r,y:r*y)
    return [d,dg/g,dg*F(9,64)**2,g,h,blind]


def tidy(x):
    return float(f"{float(x):.12g}")


def main_result():
    records=material()
    e=F(1,2)
    exact={src:distribution(records,src,e,False) for src in ("final","previous")}
    for cols in combinations(range(5),2):
        assert margins(exact["final"],cols)==margins(exact["previous"],cols)
    assert margins(exact["final"],(0,1,2,4))==margins(exact["previous"],(0,1,2,4))
    labels=["contrast","contrast_given_return","contrast_with_return_per_four_ready_roots",
            "return_per_four_eligible_roots","opposite_and_return_per_four_eligible_roots",
            "route_clock_given_return_minus_unconditional"]
    ideal={}
    frozen={}
    twice={}
    for src,sgn in (("final",1),("previous",-1)):
        values=measure(exact[src])
        assert values[:5]==[sgn*F(4,9),sgn*F(2,5),sgn*F(81,131072),F(5,64),F(1,32)]
        ideal[src]=dict(zip(labels,map(str,values)))
        real=measure(distribution(records,src,.5,True))
        close(real[2],float(values[2]))
        frozen[src]=dict(zip(labels,map(tidy,real)))
        longer=measure(distribution(records,src,sqrt(3)/2,True))
        close(longer[1],sqrt(3)*real[1])
        twice[src]=tidy(longer[1])
    assert ideal["previous"][labels[-1]]=="0" and ideal["final"][labels[-1]]=="2/15"
    shell=read("static_calibration")
    # Use the separate signed clock calibrations before differencing.
    pair=shell["row_with_key_d_inner_clock_shift_outer_trim_and_middle_squared_shift"]
    high=Decimal(pair["-1"][0])
    low=Decimal(pair["1"][0])
    a=float((high-low)/2)
    close(a,-float(shell["A_odd_response"]))
    h=F(81,131072)
    duration=pi/(6*a)
    # Check that a calibrated two-level clock in the chosen phase convention gives both readouts.
    for n in (1,2):
        for sign in (-1,1):
            phase=n*duration*sign*a
            psi=np.array([1,np.exp(1j*phase)])/sqrt(2)
            pauli_y=np.array([[0,-1j],[1j,0]])
            close(np.vdot(psi,pauli_y@psi).real,sign*sin(n*pi/6))
    error=C["settings"]["single_clock_expectation_error"]
    threshold=C["settings"]["one_sided_error"]
    bounds={}
    for eta in (.5,sqrt(3)/2):
        information=float(h)*(1-sqrt(1-(eta-error)**2))
        bounds[str(tidy(eta))]=ceil(log(threshold)/log(1-information))
    return {"source_joint_records_ideal_T":ideal,"source_joint_records_2022_material_T":frozen,
            "calibrated_odd_clock_rate_magnitude":tidy(a),
            "required_clock_angular_frequency_times_outer_proper_dwell":tidy(duration),
            "clock_periods_per_T":tidy(duration/(2*pi)),
            "twice_T_contrast_given_return_2022_material":twice,
            "opposite_and_return_per_four_ready_roots":str(h),
            "one_sided_independent_fixed_four_root_trials_sufficient":bounds,
            "error_allowance_in_clock_mean":error,"one_sided_error":threshold,
            "coincident_all_pairwise_marginals":10}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(main_result(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        if data!=path.read_bytes():
            raise SystemExit("2023 time, true tag or joint-source predictions changed")
    else:
        path.write_bytes(data)
    print("2023",hashlib.sha256(data).hexdigest()[:12])
