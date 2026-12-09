"""Microscopic pump and counterdrive sum rules; occupied sea response to a closed phase pulse."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np

HERE=Path(__file__).resolve().parent


def microscopic_bond(n0, jt, hop, cutoff):
    total_pump=2*n0
    dim=2*(total_pump+1)
    hb=np.zeros((dim,dim))
    assisted=np.zeros((dim,dim))
    # Basis |bosons on left, fermion on left (1) or right (0)>.
    for n in range(total_pump):
        matrix_element=math.sqrt((n+1)*(total_pump-n))
        for left in (0,1):
            i,j=2*n+left,2*(n+1)+left
            hb[i,j]=hb[j,i]=-jt*matrix_element/n0
        i,j=2*n,2*(n+1)+1
        assisted[i,j]=assisted[j,i]=-hop*matrix_element/n0
    evals,vecs=np.linalg.eigh(hb+assisted)
    gaps=evals-evals[0]
    gs=vecs[:,0]
    fb=np.repeat(np.arange(total_pump+1)-n0,2)
    ff=np.tile([-.5,.5],total_pump+1)
    expected_bare=-gs@hb@gs
    expected_assisted=-gs@assisted@gs
    spectra={}
    for name,probe,target in (("pump",fb,expected_bare+expected_assisted),
                              ("compensated",fb-ff,expected_bare),("matter",ff,expected_assisted)):
        strengths=(vecs.T@(probe*gs))**2
        weights=2*gaps*strengths
        moment=float(np.sum(weights))
        assert abs(moment-target)<3e-11
        significant=np.flatnonzero(weights>1e-10*moment)
        susceptibility=float(np.sum(2*strengths[1:]/gaps[1:]))
        spectra[name]=dict(total_double_commutator=moment, static_susceptibility=susceptibility,
                           positive_spectrum_frequency_bound=math.sqrt(moment/susceptibility),
                           below_cutoff_fraction=float(sum(weights[gaps<cutoff])/moment),
                           first_bright_gap=float(gaps[significant[0]]), first_bright_moment=float(weights[significant[0]]))
    diff=(fb-ff)[:,None]-(fb-ff)[None,:]
    assert np.max(abs(diff*assisted))==0
    return dict(dim=dim,total_pump=total_pump,fermions=1,cutoff=cutoff,ground_energy=evals[0],
                minus_bare_link_expectation=expected_bare,minus_assisted_link_expectation=expected_assisted,probes=spectra)


def sea(size,angle,jt,n0,holds):
    k=2*np.pi*(np.arange(size)+.5)/size
    f1=2*np.cos(angle)*np.sin(k)
    f3=-2*np.sin(angle)*np.sin(3*k)
    f=f1+f3
    x,y,z=np.ix_(f,f,f)
    energy=np.sqrt(x*x+y*y+z*z)
    next_energy=np.roll(energy,-1,axis=2)
    zz=np.roll(z,-1,axis=2)
    gaps=energy+next_energy
    q=2*np.pi/size
    overlap=1-(x*x+y*y+z*zz)/(energy*next_energy)
    moment_integrand=gaps*overlap
    moment=float(np.mean(moment_integrand))
    # Two massless |m| families. The cosine profile has mean square 1/2.
    partial=[float(4*np.sin(r*q/2)**2*np.mean(z*fr[None,None,:]/energy)) for r,fr in ((1,f1),(3,f3))]
    assert math.isclose(sum(partial),moment,rel_tol=2e-12)
    bare=jt*4*np.sin(q/2)**2
    ky=2*np.mean(energy*next_energy*overlap/gaps)+bare/2
    susceptibility_floor=n0**2/(2*ky)
    return dict(length=size, q=q, bare_or_compensated_moment=bare, matter_interband_moment=moment,
                signed_one_and_three_step_parts=partial,pump_alone_moment=bare+moment,
                large_occupation_compensated_static_susceptibility_floor=susceptibility_floor,
                lowest_compensated_line_frequency_ceiling=math.sqrt(bare/susceptibility_floor),
                bare_share_of_pump_moment=bare/(bare+moment),continuum_edge=float(np.min(gaps)),
                post_cycle_matter_work_per_squared_angle=[float(np.mean(moment_integrand*(1-np.cos(gaps*t)))) for t in holds])


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    mat=json.loads((HERE/cfg["material"]).read_text(encoding="utf-8"))[-1]["root"]
    holds=[.7,1.3]
    return dict(fixed_phase_hold_times=holds,
                finite_original_sea=[sea(n,mat["angle"],cfg["Jn0"],cfg["n0"],holds) for n in (16,32,64)],
                exact_single_edge=microscopic_bond(cfg["n0"],cfg["Jn0"],math.cos(mat["angle"]),.05))


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for p,q in zip(a,b): compare(p,q)
    else:
        assert math.isclose(a,b,rel_tol=3e-8,abs_tol=4e-12),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=run()
    path=HERE/"independent_results.json"
    if args.check:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("PASS 3455 independent")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
