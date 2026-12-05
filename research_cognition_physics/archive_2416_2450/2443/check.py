"""Expand the actual old three-terminal ledger into a finite area-force protocol."""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def rounded(x):
    return round(float(x),10)+0.


def transitions(duration, p, z):
    spec=importlib.util.spec_from_file_location("thermal_old", HERE.parent/"2440"/"independent_check.py")
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    U=old.thermodynamic_contact(duration)
    weights=np.prod(np.where(old.counts,p,1-p),axis=1)
    rho=(old.identity+z*old.history)/2
    rows=[]
    for n,ni in enumerate(old.counts):
        for m,nf in enumerate(old.counts):
            k=U[2*m:2*m+2,2*n:2*n+2]
            prob=weights[n]*np.trace(k@rho@k.conj().T).real
            if prob > 1e-12:
                change=nf-ni
                assert sum(change)==0
                rows.append((prob,change))
    assert abs(sum(prob for prob,_ in rows)-1)<1e-11
    return rows


def entropy(y):
    # Entropy of a Gibbs two-level system for y=beta*gap.
    return np.logaddexp(0.,-y)+y/(1+np.exp(y))


def compute():
    d=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    p=d["occupation"]
    beta=math.log((1-p)/p)
    alpha=beta*p*(1-p)
    g=np.array(d["all_event_gap_slopes"],dtype=float)
    b=g[1]-g[0]
    k=alpha*b*sum(g)
    kt=k-alpha*(g@g)
    mean_only=np.ones(3)/math.sqrt(6)+np.array([-1.,1.,0.])/2
    kg=alpha*sum(mean_only)*(mean_only[1]-mean_only[0])
    assert kg-alpha*(mean_only@mean_only)>0 and kt>0
    receipts=[]
    for z in (1.,-1.):
        rows=transitions(d["pulse_time"],p,z)
        assert len({tuple(dn) for _,dn in rows})==7  # unchanged or all six directed exchanges
        wrong=0.
        average=np.zeros(3)
        heat_squared=0.
        for weight,dn in rows:
            average+=weight*dn
            heat_squared+=weight*dn[1]**2
            proxy=alpha*sum(g)*(g@dn)/k
            weak_proxy=alpha*sum(mean_only)*(mean_only@dn)/kg
            assert abs(proxy-dn[1])<1.e-10
            assert abs(weak_proxy-dn[1]-.5*dn[2])<1.e-10
            wrong+=weight*(dn[2]!=0)
        assert abs(average[2])<1.e-10
        receipts.append({"source_axis":int(z),"mean_transfers":[rounded(x) for x in average],
                         "prob_any_error_in_mean_only_design":rounded(wrong),
                         "mean_absolute_error_in_mean_only_design":rounded(wrong/2),
                         "mean_catch_work_at_M32":rounded(heat_squared*b*b/(2*32*k))})
    finite=[]
    for M in d["thermal_arrays_on_one_boundary"]:
        case={"registered_thermal_copies":M}
        for sign,key in [(1,"plus"),(-1,"minus")]:
            x=-b*sign/(M*k)
            assert min(1+g*x)>0
            linear=-M*alpha*sum(g)*x
            actual=M/beta*sum(entropy(beta*(1+g*x))-entropy(beta))
            bound=float(np.sum(g*g))*(1+beta+max(g)/(2*M))/(32*M*beta)
            assert abs(linear-sign)<1.e-10 and abs(actual-sign)<=bound
            case[key]={"area_shift":rounded(x),"T_delta_S_equilibrium":rounded(actual)}
        case["uniform_finite_step_error_upper"]=rounded(bound)
        finite.append(case)
    a=d["lecithin"]
    return {"round":2443,"frozen_stiffness":rounded(k),"equilibrated_stiffness":rounded(kt),
            "equilibrated_to_frozen_ratio":rounded(kt/k),
            "largest_admissible_equilibrated_fraction_for_all_events":rounded(1-2*math.sqrt(2)/3),
            "old_heat_ledger_expanded":receipts,"finite_area_calibrations":finite,
            "bilayer_area_modulus_N_per_m":rounded(a["area_modulus_dyn_per_cm"]*1e-3),
            "bilayer_entropy_slope_J_per_m2_K":rounded(-a["tension_temperature_slope_dyn_per_cm_K"]*1e-3),
            "bilayer_tension_slope_from_reported_expansion_N_per_m_K":rounded(-1e-3*a["area_modulus_dyn_per_cm"]*a["reported_area_expansivity_per_K"]),
            "bilayer_expansivity_inferred_per_K":rounded(-a["tension_temperature_slope_dyn_per_cm_K"]/a["area_modulus_dyn_per_cm"])}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    data=(json.dumps(compute(),ensure_ascii=False,indent=2)+"\n").encode()
    out=HERE/"results.json"
    if args.check or out.exists():
        assert data==out.read_bytes()
    else:
        out.write_bytes(data)
    print("2443 main",hashlib.sha256(data).hexdigest()[:12])
