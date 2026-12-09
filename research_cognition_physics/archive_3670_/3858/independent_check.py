"""Two independent physical controls, constrained 10-site histograms, and phase-sensitive cyclic work."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def calc(cfg):
    n=cfg["sites"]
    words=[m for m in range(1<<(n-1)) if not m & (m<<1)]
    ds=np.array([[(m>>j)&1 for j in range(n-1)] for m in words],dtype=float)
    pop=1+np.pad(ds,((0,0),(0,1)))-np.pad(ds,((0,0),(1,0)))
    j=np.arange(1,n+1)
    a=(pop-1)@j
    b=(pop-1)@((-1.)**j)/2
    assert np.array_equal(a,-ds.sum(axis=1)) and np.array_equal(b,ds@((-1.)**j[:-1]))
    u,v=cfg["tilt_step_hz"],cfg["stagger_step_hz"]
    h0=np.diag(2*cfg["mass_hz"]*a+cfg["reference_stagger_hz"]*b)
    for k,m in enumerate(words):
        for e in range(n-1):
            target=m^(1<<e)
            if target in words:
                h0[k,words.index(target)]=-cfg["hopping_matrix_element_hz"]
    h1=h0+np.diag(u*a+v*b)
    bare,vs=np.linalg.eigh(h0)
    shifted,ws=np.linalg.eigh(h1)
    x,y=words.index(0),words.index(1<<(cfg["coherent_edge_one_based"]-1))
    ket=np.zeros(len(words),complex)
    ket[x],ket[y]=1/math.sqrt(2),1j/math.sqrt(2)
    kets=[ket,ket.conjugate()]
    def density(state,op):
        return float(np.vdot(state,op@state).real)
    def evolve(state,dt):
        return ws@(np.exp(-2j*math.pi*dt*shifted)*(ws.T@state))
    z_energy=[abs(vs.T@state)**2 for state in kets]
    assert np.allclose(z_energy[0],z_energy[1])
    outputs={}
    for ms in cfg["hold_ms"]:
        t=ms/1000
        out=[]
        for state in kets:
            after=evolve(state,t)
            pa,pf=np.abs(state)**2,np.abs(after)**2
            wa=float(u*((pa-pf)@a))
            wb=float(v*((pa-pf)@b))
            energy=density(after,h0)-density(state,h0)
            assert abs(wa+wb-energy)<2e-11
            out.append({"tilt_hHz":wa,"stagger_hHz":wb,"sum_hHz":wa+wb})
        u1=(ws*np.exp(-2j*math.pi*t*shifted))@ws.T
        trans=abs(vs.T@u1@vs)**2
        work=bare[:,None]-bare[None,:]
        tpm=[]
        for pn in z_energy:
            joint=trans*pn[None,:]
            tpm.append(float(np.sum(joint*work)))
        assert abs(tpm[0]-tpm[1])<2e-10
        outputs[str(ms)]={"plus_i":out[0],"minus_i":out[1],
                          "phase_change_tilt_hHz":out[0]["tilt_hHz"]-out[1]["tilt_hHz"],
                          "phase_change_stagger_hHz":out[0]["stagger_hHz"]-out[1]["stagger_hHz"],
                          "phase_change_sum_hHz":out[0]["sum_hHz"]-out[1]["sum_hHz"],
                          "record_Z_times_stagger_work_hHz":(out[0]["stagger_hHz"]-out[1]["stagger_hHz"])/2,
                          "rank_one_real_energy_TPM_both_hHz":sum(tpm)/2}
    assert len(words)==89
    err=2*cfg["occupation_readout_each_mean"]*max(u,v)
    return {"dimension":len(words),"one_body_A_range":[float(min(a)),float(max(a))],
      "one_body_B_range":[float(min(b)),float(max(b))],"initial_physical_words":[pop[x].astype(int).tolist(),pop[y].astype(int).tolist()],
      "initial_A":float(abs(ket)**2@a),"initial_B":float(abs(ket)**2@b),
      "source_work_initial_slope_magnitude_hHz_per_second":2*math.pi*u*cfg["hopping_matrix_element_hz"],
      "per_source_work_reconstruction_absolute_bound_hHz":err,"windows":outputs}


def check(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(check(a[key],b[key]) for key in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(check(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-9,abs_tol=2e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    cfg=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    out=calc(cfg)
    file=HERE/"independent_results.json"
    if args.check:
        assert check(out,json.loads(file.read_text(encoding="utf-8")))
        print("3858 89-state two-source cyclic work, energy conservation and TPM distinction verified")
    else:
        file.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
