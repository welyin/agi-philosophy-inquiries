import argparse
import importlib.util
import json
import math
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("pin_3786", HERE/"check.py")
pin=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pin)

def run(q):
    d=pin.read(q["origin"])
    old=pin.read(d["source"])
    v=old["interaction_over_h_GHz"]
    ha,delta,ea,va,eb,vb,_,_=pin.make_model(d,old)
    active=ea<old["high_band_cost_V"]/2
    sel=np.flatnonzero(active)
    grids=q["motion_grid"]
    sim=pin.evolve(ha,delta,va[:,sel],grids,[q["duration_ns"]],v)
    diff=v*(eb[:,None]-ea[sel])
    table={}
    for mesh in grids:
        U=sim[mesh][0]
        trans=abs(vb.conj().T@U)**2
        cal={}
        for T in d["temperatures_K"]:
            p=pin.prob_spectrum(ea,pin.HK*v*1e9,T)
            tail=sum(p[~active])
            joint=trans*p[sel]
            rows=[]
            for t in q["wait_ns"]:
                chi=np.sum(joint*np.exp(2j*math.pi*t*diff))
                # Independently compare both laboratory-time branch histories in the site basis.
                first=U*np.exp(-2j*np.pi*v*t*ea[sel])
                last=vb@(np.exp(-2j*np.pi*v*t*eb)[:,None]*(vb.conj().T@U))
                overlap=np.sum(p[sel]*np.sum(last.conj()*first,axis=0))
                assert abs(overlap-chi)<2e-10
                unresolved=joint[abs(diff)>q["transition_bandwidth_GHz_for_clock_bound"]].sum()+tail
                # Per energy reading, independent worst sign; missing high transitions uninformative.
                phase_bound=2*math.pi*(2*q["energy_resolution_each_read_MHz"]*1e-3*t +
                       q["wait_clock_ps"]*1e-3*q["transition_bandwidth_GHz_for_clock_bound"])
                rows.append({"wait_ns":t,"real":float(chi.real),"imag":float(chi.imag),
                             "abs_chi":abs(chi),"negativity":abs(chi)/2,"unresolved_probability":float(unresolved),
                             "finite_clock_energy_complex_error":phase_bound+2*unresolved})
            cal[str(T)]=dict(rows=rows,mean_work_over_h_MHz=float(np.sum(diff*joint))*1e3,
                             initial_tail=float(tail))
        table[str(mesh)]=cal
    per_temp=q["number_train_hold_components"]
    fitted_components=2*len(d["temperatures_K"])*per_temp
    n=math.ceil(2*math.log(2*fitted_components/q["family_failure_probability"])/
                q["component_stat_halfwidth"]**2)
    return dict(calibration_and_holdout=table, shots_per_component=n,
                total_independent_preparations=len(d["temperatures_K"])*(1+per_temp)*n,
                duration_with_longest_wait_and_latch_ns=q["duration_ns"]+max(q["wait_ns"])+q["target_endpoint_analysis_ns"],
                measured=False)

def clean(v):
    if isinstance(v,dict):return {k:clean(w) for k,w in v.items()}
    if isinstance(v,list):return [clean(w) for w in v]
    if isinstance(v,float):return 0. if abs(v)<1e-11 else float(format(v,'.9g'))
    return v

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=clean(run(pin.read("independent_inputs.json")))
    p=HERE/"independent_results.json"
    if args.check:
        assert pin.close(out, pin.read(p.name))
        print("3786 original partner clock histories, work distribution and detector bounds reproduced")
    else:
        p.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
