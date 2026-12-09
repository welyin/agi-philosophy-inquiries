"""Force-balanced open port, end conversion and actual normal-mode response."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np

BASE=Path(__file__).resolve().parent


def sample(length,cfg):
    sites=length+1
    nf=np.asarray(cfg["numbers"])
    hop=np.asarray(cfg["hoppings"])
    rel=np.asarray(cfg["relative_interactions"])
    rho=nf*hop/2
    lam=cfg["locking_energy"]
    rred=rho.prod()/rho.sum()
    rot=np.arccosh(1+lam/(2*rred))
    g0l=np.cosh(rot/2)**2/(rred*np.sinh(rot)*np.sinh(sites*rot))
    gll=np.cosh(rot*(length+.5))*np.cosh(rot/2)/(rred*np.sinh(rot)*np.sinh(sites*rot))
    share=rho/rho.sum()
    lap=np.diag(np.r_[1.,np.full(sites-2,2.),1.])-np.diag(np.ones(sites-1),1)-np.diag(np.ones(sites-1),-1)
    eye=np.eye(sites)
    stiff=np.block([[rho[0]*lap+lam*eye,-lam*eye],[-lam*eye,rho[1]*lap+lam*eye]])
    mass=np.zeros_like(stiff)
    mass0=(nf/2)**2/(nf*rel/2+lam)
    c=math.sqrt(rho.sum()/sum(mass0))
    for i in (0,1):
        block=slice(i*sites,(i+1)*sites)
        inv_inertia=((nf[i]*rel[i]/2+lam)*eye+nf[i]*hop[i]*lap/2)/(nf[i]/2)**2
        mass[block,block]=np.linalg.inv(inv_inertia)
    read=np.zeros(2*sites)
    read[length]=1
    read[-1]=-1
    rows=[]
    for source,anchor in (("one",1),("one",0),("balanced",1)):
        f=np.zeros(2*sites)
        f[0]=1
        if source=="balanced": f[sites]=-1
        pin=(anchor+1)*sites-1
        keep=np.arange(2*sites)!=pin
        k=stiff[np.ix_(keep,keep)]
        m=mass[np.ix_(keep,keep)]
        steady=np.zeros_like(f)
        steady[keep]=np.linalg.solve(k,f[keep])
        if source=="balanced": direct=g0l
        else: direct=share[1]*g0l + (share[0] if anchor==1 else -share[1])*gll
        assert abs(read@steady-direct)<1e-10
        reaction=(stiff@steady-f)[pin]
        assert abs(reaction+sum(f))<1e-10
        sqrt_m=np.linalg.cholesky(m)
        inv=np.linalg.inv(sqrt_m)
        evals,v=np.linalg.eigh(inv@k@inv.T)
        assert evals[0]>0
        omega=np.sqrt(evals)
        weights=((read[keep]@inv.T@v)*(v.T@inv@f[keep]))/evals
        assert abs(sum(weights)-direct)<2e-9
        fractions=[.5,1.,1.5,2.]
        times=[a*length/c for a in fractions]
        rows.append(dict(source=source,clamped_medium=anchor+1,analytic_static_remote_difference=direct,
                         support_torque=reaction,quadratic_work_at_unit_source=float(f@steady)/2,
                         step_at_half_one_three_halves_two_common_traversals=[float(weights@(1-np.cos(omega*t))) for t in times]))
    return dict(length=length,static_decay_length=1/rot,endpoint_to_endpoint_green=g0l,
                same_endpoint_green=gll,common_wave_speed=c,traversal_time=length/c,rows=rows)


def run():
    cfg=json.loads((BASE/"inputs.json").read_text(encoding="utf-8"))
    return dict(arms=[sample(n,cfg) for n in (24,48,96)],demonstration_source_torque=.005)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for p,q in zip(a,b):compare(p,q)
    elif isinstance(a,str):assert a==b
    else:assert math.isclose(a,b,rel_tol=2e-7,abs_tol=1e-9),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=run()
    path=BASE/"independent_results.json"
    if args.check:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("PASS 3474 independent")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
