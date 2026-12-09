"""Relax both fields and the frequency at fixed charge in a local mass modulation."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def solve_deformed(model, seed, q, scale):
    r,u,s,om = seed
    h=r[0]
    base=2/h**2
    for step in range(14):
        gap=scale-s/r
        ru=model.lap(u,h)+(gap**2-om**2)*u
        rs=model.lap(s,h)+(scale**2+2*(u/r)**2)*s-2*scale*u**2/r
        rq=8*math.pi*h*om*(u@u)/q-1
        if max(np.max(abs(ru)),np.max(abs(rs)),abs(rq))<1e-9:
            return u,s,om
        mix=-2*gap*u/r
        src=np.zeros((len(r),2,2))
        src[:,0,0],src[:,1,0],src[:,0,1]=-ru,-rs,2*om*u
        move=model.inverse_blocks(base+gap**2-om**2,mix,2*mix,
                                  base+scale**2+2*(u/r)**2,src,-1/h**2)
        qu=16*math.pi*h*om*u/q
        dw=(-rq-qu@move[:,0,0])/(8*math.pi*h*(u@u)/q+qu@move[:,0,1])
        du,ds=(move[:,:,0]+dw*move[:,:,1]).T
        u,s,om=u+du,s+ds,om+dw
    raise RuntimeError("fixed charge iteration did not converge")


def energy(r,u,s,om,scale):
    h=r[0]
    gradients=(np.diff(np.pad(u,1))**2 + np.diff(np.pad(s,1))**2/2).sum()/h**2
    terms=om**2*(u@u)+np.sum((scale-s/r)**2*u**2 + scale**2*s**2/2)
    return 4*math.pi*h*(gradients+terms)


def observe(model,seed,q,cfg):
    r,u,s,om=seed
    h=r[0]
    res=[]
    e0=energy(r,u,s,om,1.)
    for k in cfg["source_wavenumbers"]:
        shape=np.sinc(k*r/math.pi)
        slope=4*math.pi*h*(shape@(2*u**2*(1-s/r)+s**2))
        grad_basis=-k**2 * 4*math.pi*h*(shape@(2*u**2+s**2))
        differences=[]
        for epsilon in cfg["finite_differences"]:
            energies=[]
            for sign in [-1,1]:
                scale=np.exp(sign*epsilon*shape)
                u1,s1,w1=solve_deformed(model,seed,q,scale)
                energies.append(energy(r,u1,s1,w1,scale))
            differences.append((energies[1]-energies[0])/(2*epsilon))
        richardson=(4*differences[1]-differences[0])/3
        assert math.isclose(richardson,slope,rel_tol=4e-8,abs_tol=1e-8)
        res.append({"k":k,"E0":e0,"dE_du":slope,"dE_over_E":slope/e0,
                    "solved_central_differences":differences,"extrapolated":richardson,
                    "Laplacian_operator_slope_over_E":grad_basis/e0,
                    "alternative_update_over_E":(slope+cfg["derivative_operator_coefficient"]*grad_basis)/e0})
    return res


def evaluate(cfg):
    spec=importlib.util.spec_from_file_location("old_radial",HERE/cfg["original_solver"])
    model=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    samples=[]
    for q in cfg["bar_charges"]:
        seed=None
        rows=[]
        for n in cfg["intervals"]:
            seed=model.solve(q,cfg["direct_box"],n,seed)
            rows.append(observe(model,seed,q,cfg))
        assert max(abs(a["dE_over_E"]-b["dE_over_E"]) for a,b in zip(*rows))<8e-5
        assert abs(rows[-1][0]["dE_over_E"]-1)<2e-5
        samples.append({"bar_Q":q,"meshes":rows})
    return {"samples":samples}


def same(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(same(v,y[k]) for k,v in x.items())
    if isinstance(x,list):
        return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=1e-7,abs_tol=1e-9)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    result=evaluate(read("inputs.json"))
    if ap.parse_args().check:
        assert same(result,read("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("3320 fixed-charge mass modulations agree with the local scale source")
