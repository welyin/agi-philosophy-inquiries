"""Resolve the four-link phase with an energy-resolved joint click after autonomous motion."""
import argparse
import json
import math
import sys
from pathlib import Path
sys.dont_write_bytecode = True
import check as core
from check import np
HERE=Path(__file__).resolve().parent


def compute(p):
    d=core.read(p["parent"])
    el,er,*_=core.wells(d)
    n=len(el)
    a,b=p["left_levels"]
    t=p["time_ns"]
    j=p["tunnel_MHz"]*.0005
    x=2*np.pi*j*t
    delta=x-math.sin(x)
    eta=np.pi*(el[b]-el[a])*t
    out={}
    for case,phi in enumerate(d["quartet_phases"]):
        link=core.quartet(n,phi)
        h=np.block([[np.diag(el),-j*link.conj().T],[-j*link,np.diag(er)]])
        e,v=np.linalg.eigh(h)
        transfer=v[n:] @ (np.exp(-2j*np.pi*(e-e[0])*t)[:,None]*v[:n].conj().T)
        events={}
        for offset in p["phase_offsets_rad"]:
            psi=np.zeros(n,complex)
            psi[a]=1/np.sqrt(2)
            psi[b]=np.exp(1j*(eta+offset))/np.sqrt(2)
            actual=abs(transfer@psi)**2
            for m in [p["right_reference"],p["right_test"]]:
                z=((er[m]+el)*np.pi*t)
                coeff=(1j*x*np.exp(-1j*z)*np.sinc((er[m]-el)*t)*link[m,:])
                leading=abs(coeff@psi)
                lo=max(0.,leading-delta)**2
                hi=min(1.,(leading+delta)**2)
                assert lo-1e-10<=actual[m]<=hi+1e-10
                events[f"{offset:.8f},{m}"]={"actual":float(actual[m]),
                                                 "certified_first_amplitude_bounds":[lo,hi]}
        tr=p["hold_temperature_K"]
        hz=6.62607015e-34/1.380649e-23*1e9
        weights=np.exp(-(el-el[0])*hz/tr)
        t2=p["hold_time_ns"]
        long=core.right_probability(el,er,link,p["tunnel_MHz"],[weights/weights.sum()],[t2])
        out[str(case)]={"events":events,"late_right":long[t2][0]}
    return {"candidate":out,"input_phase_rad":eta,
            "preparation_gap_MHz":float(1000*(el[b]-el[a])),
            "nearest_right_test_gap_MHz":float(1000*min(er[1]-er[0],er[2]-er[1])),
            "per_point_other_error":math.sin(p["phase_halfwidth_rad"]/2)+x*p["control_fractional_amplitude_error"],
            "shots_sufficient_for_sampling_halfwidth_95pct":math.ceil(math.log(40)/(2*p["event_halfwidth"]**2))}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    result=compute(core.read("phase_inputs.json"))
    path=HERE/"phase_results.json"
    if ap.parse_args().check:
        assert core.agrees(result,core.read(path))
        print("3793 loaded plaquette discriminator and late position holdout reproduced")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
