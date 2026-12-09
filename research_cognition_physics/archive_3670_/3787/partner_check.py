import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("sample_3787",HERE/"check.py")
rd=importlib.util.module_from_spec(spec)
spec.loader.exec_module(rd)

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def spectrum_test(p):
    prob=np.pad(np.sort(p)[::-1],(0,(-len(p))%3))
    blocks=prob.reshape(-1,3)
    hi, med, lo=blocks.T
    signed=1/3-med.sum()
    room=hi-med if signed>=0 else med-lo
    levels=med + (signed*room/room.sum() if room.sum()>0 else 0.)
    triple=np.repeat(levels,3)
    gap=.5*((hi-lo).sum()+abs(signed))
    assert abs(triple.sum()-1)<1e-12 and abs(.5*abs(triple-prob).sum()-gap)<1e-12
    best_root_squared=np.square(np.sqrt(blocks).sum(axis=1)).sum()/3
    return dict(triple_trace_distance=gap,bell_fidelity_upper_exact_target=best_root_squared)

def run(d):
    old=read(HERE/d["sheet"])
    pin=read(HERE/d["pin"])
    frames={}
    for flux in (6,7):
        specimen=rd.Sample(flux,old,pin)
        frames[flux]=np.linalg.eigh(specimen.matrices(*d["seam_angles"])[2])
    ea,va=frames[6]
    eb,vb=frames[7]
    dist={}
    for t in d["initial_bath_comparison_K"]:
        p=np.exp(-(eb-eb[0])*6.62607015e-34*old["interaction_over_h_GHz"]*1e9/(1.380649e-23*t))
        p/=p.sum()
        dist[str(t)]={**spectrum_test(p),"weight_low_seven":p[:7].sum(),
                      "upper_with_trace_uncertainty":1-max(0.,spectrum_test(p)["triple_trace_distance"]-d["target_trace_uncertainty"])**2}
    capture={}
    for setting in d["site_phase_kicks_rad"]:
        diag=np.exp(1j*setting*specimen.occ[:,0])
        A=vb[:,:7].conj().T@(diag[:,None]*va[:,:3])
        left,sv,right=np.linalg.svd(A,full_matrices=False)
        recovery=sv[-1]*(right.conj().T/sv)@left.conj().T
        assert np.linalg.norm(recovery@A-sv[-1]*np.eye(3))<1e-11
        assert max(np.linalg.svd(recovery,compute_uv=False))<1+1e-10
        capture[str(setting)]=dict(capture_probabilities=sv**2,uniform_input_mean=np.mean(sv**2),
                                    uniform_heralded_exact_reversal=sv[-1]**2)
    return dict(uniform_seven=spectrum_test(np.ones(7)/7),actual_Gibbs_targets=dist,
                sudden_change_no_evolution_singular_values=capture,
                uniform_seven_confined_exact_distance=1/7,physical_decoder=False)

def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,np.ndarray):return [clean(y) for y in x]
    if isinstance(x,(float,np.floating)):return float(format(x,'.9g'))
    return x

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=clean(run(read(HERE/"partner_inputs.json")))
    dest=HERE/"partner_results.json"
    if args.check:
        assert out==read(dest)
        print("3787 input partner spectrum, fidelity ceilings and heralded filter checked")
    else:
        dest.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
