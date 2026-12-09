"""From a binned loaded-link spectrum to finite-duration right-well probabilities."""
import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
def read(s):
    return json.loads((HERE/s).read_text(encoding="utf8"))


def wells(d):
    base = read(d["base"])
    spec = importlib.util.spec_from_file_location("seven_flux_3793", HERE / d["model"])
    seven = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(seven)
    old, pin, prior = (read(base[k]) for k in ("sheet","pin","prior_load"))
    f = old["interaction_over_h_GHz"]
    s = seven.Sample(base["flux"], old, pin)
    _, _, bare = s.matrices(*prior["fixed_twists_rad"])
    x,y=prior["A"]
    a=s.occ[:,x+s.nx*y]
    x,y=prior["B"]
    b=s.occ[:,x+s.nx*y]
    h = bare + np.diag(s.u*a)
    q=base["q0"]
    el,l=np.linalg.eigh(h-np.diag(q*(b-a)))
    er,r=np.linalg.eigh(h+np.diag(q*(b-a)))
    return f*el, f*er, l, r, b, q, seven.HK*1e9


def quartet(n, phase):
    z=np.exp(1j*phase)
    h=np.array([[1,1,1,1],[1,z,-1,-z],[1,-1,1,-1],[1,-z,-1,z]])/2
    ans=np.eye(n,dtype=complex)
    ans[:4,:4]=h
    return ans


def clipped_moment_bounds(nu, mass, t, cfg):
    cutoff=cfg["central_window_GHz"]
    width=cfg["bin_width_MHz"]*.001
    bins=np.linspace(-cutoff,cutoff,round(2*cutoff/width)+1)
    counts=np.histogram(nu.ravel(), bins, weights=mass.ravel())[0]
    # Separate sum for the tiny tail avoids cancellation in 1-sum(counts).
    tail=np.sum(mass[abs(nu)>cutoff])
    assert abs(np.sum(counts)+tail-1)<1e-10
    center=(bins[1:]+bins[:-1])/2
    kernel=np.sinc(t*center)**2
    eps=np.pi*t*width/3
    tv=cfg["total_variation_halfwidth_design"]
    lo=max(0.,counts@np.maximum(0,kernel-eps)-tv)
    hi=min(1.,counts@np.minimum(1,kernel+eps)+tail*min(1.,1/(np.pi*cutoff*t)**2)+tv)
    return lo,hi,tail


def right_probability(el,er,u,j_mhz,weights,times,detuning=0.):
    # Frequencies in GHz; full electronic dimension and both mechanical positions.
    jj=j_mhz*.0005
    n=len(el)
    h=np.block([[np.diag(el),-jj*u.conj().T],[-jj*u,np.diag(er+detuning)]])
    e,v=np.linalg.eigh(h)
    left=v[:n].conj().T
    right=v[n:]
    out={}
    for t in times:
        tr=abs(right @ (np.exp(-2j*np.pi*(e-e[0])*t)[:,None]*left))**2
        out[t]=[float(np.sum(tr*p)) for p in weights]
    return out


def release_bound(lo,hi,x):
    if x<=np.pi/2:
        delta=x-np.sin(x)
        max_p=np.sin(x)**2
    else:
        # Odd orders only; the elementary term can become looser than unitarity.
        delta=math.sinh(x)-x if x<8 else float("inf")
        max_p=1.
    left=max(0.,x*np.sqrt(lo)-delta)**2
    right=min(max_p,(x*np.sqrt(hi)+delta)**2)
    return float(left),float(right)


def run(d):
    el,er,l,r,b,q,hk=wells(d)
    nu=er[:,None]-el[None,:]
    temps=d["temperatures_K"]
    weights=[]
    for t in temps:
        w=np.exp(-(el-el[0])*hk/t)
        weights.append(w/w.sum())
    models={f"local_{phase}":r.conj().T @ (np.exp(2j*q*phase*b)[:,None]*l) for phase in (0,1)}
    models.update({f"four_{k}":quartet(len(el),phi) for k,phi in enumerate(d["quartet_phases"])})
    assert np.max(abs(abs(models["four_0"])**2-abs(models["four_1"])**2))<1e-12
    result={}
    for name,u in models.items():
        assert np.linalg.norm(u.conj().T@u-np.eye(len(el)))<1e-10
        settings={}
        for j in d["tunnel_MHz"]:
            exact=right_probability(el,er,u,j,weights,d["times_ns"])
            for k,temp in enumerate(temps):
                p=weights[k]
                mass=abs(u)**2*p
                table={}
                for t in d["times_ns"]:
                    x=np.pi*j*.001*t
                    p2=float(x*x*np.sum(mass*np.sinc(t*nu)**2))
                    lo,hi,tail=clipped_moment_bounds(nu,mass,t,d)
                    bounds=release_bound(lo,hi,x)
                    assert bounds[0]-1e-9<=exact[t][k]<=bounds[1]+1e-9
                    table[str(t)]={"second_order":p2,"exact":exact[t][k],
                                   "binned_all_phase_bounds":bounds,"central_omitted_mass":float(tail)}
                settings[f"{j},{temp}"]=table
        result[name]=settings
    weak={}
    for det in d["single_lines_detuning_MHz"]:
        tlist=d["weak_probe_times_ns"]
        j=d["weak_probe_mhz"]
        eq=right_probability(el,er,models["local_1"],j,weights,tlist,.001*det)
        for t in tlist:
            x=np.pi*j*.001*t
            for k,temp in enumerate(temps):
                m=abs(models["local_1"])**2*weights[k]
                quadrature=float(np.sum(m*np.sinc((nu+.001*det)*t)**2))
                weak[f"{det},{t},{temp}"]={"spectral_moment":quadrature,"weak_observed":eq[t][k],
                                           "exact_remainder_check":eq[t][k]-x**2*quadrature}
    return {"release":result,"detuned_weak_probe":weak}


def agrees(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(agrees(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(agrees(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-8,rel_tol=2e-6)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    data=run(read("inputs.json"))
    path=HERE/"results.json"
    if ap.parse_args().check:
        assert agrees(data,read(path))
        print("3793 binned transition strengths, finite-time bounds and phase rival reproduced")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
