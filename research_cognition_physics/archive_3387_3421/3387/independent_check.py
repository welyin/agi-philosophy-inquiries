"""Finite holonomy versus the local transverse Hessian of one Gaussian flavor."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np


HERE=Path(__file__).resolve().parent


def quantities(n,kappa):
    x=2*np.pi*np.arange(n)/n
    perp=np.meshgrid(x,x,x,indexing="ij")
    gamma=np.arccosh(1/(2*kappa)-sum(np.cos(y) for y in perp))
    r=np.exp(-n*gamma)
    b=4*r/(1-r)**2
    twist=np.log1p(b*np.sin(np.pi/4)**2).sum()
    seam_wire_curvature=b.sum()/2
    phase=np.meshgrid(x,x,x,x,indexing="ij",sparse=True)
    base=1-2*kappa*sum(np.cos(y) for y in phase)
    shifted=base+2*kappa*(np.cos(phase[0])-np.cos(phase[0]+np.pi/(2*n)))
    direct=np.log1p((shifted-base)/base).sum()
    assert abs(twist-direct)<2e-10
    g=1/base
    j=2*kappa*np.sin(phase[1])
    contact=2*kappa*np.cos(phase[1])*g
    winding=(contact-j*j*g*g).mean()
    assert abs(seam_wire_curvature/n**2-winding)<2e-13
    q=2*np.pi/n
    mq=np.roll(g,-1,axis=0)
    kernel=(contact-j*j*g*mq).mean()
    local=.5*np.mean(j*j*(g-mq)**2)/(4*np.sin(q/2)**2)
    assert abs(kernel-winding-4*np.sin(q/2)**2*local)<4e-14
    return {"L":n,"kappa":kappa,"gamma_min":gamma.min(),"twist_pi_over_2_total":twist,
            "twist_uniform_link_curvature_per_site":winding,
            "transverse_q":q,"transverse_kernel_per_site_per_mean_square":kernel,
            "spatial_curvature_after_winding_subtraction":local,
            "bare_plaquette_curvature_2k4":2*kappa**4}


def exact_modulated(n,kappa,amplitude):
    # Keep the full x wire for a transverse cos(2*pi*x/L) while resolving other axes.
    angles=2*np.pi*np.arange(n)/n
    sites=np.arange(n)
    shift=np.roll(np.eye(n),1,axis=0)
    common=np.eye(n)-kappa*(shift+shift.T)
    free=changed=0.
    for ky,kz,kw in itertools.product(angles,repeat=3):
        other=np.cos(kz)+np.cos(kw)
        k_base=common-2*kappa*(np.cos(ky)+other)*np.eye(n)
        k_field=common.copy()
        k_field[sites,sites]-=2*kappa*(np.cos(ky+amplitude*np.cos(angles))+other)
        free+=np.linalg.slogdet(k_base)[1]
        changed+=np.linalg.slogdet(k_field)[1]
    return changed-free


def run():
    rows=[quantities(n,k) for k in (.1,.12) for n in (4,6,8,12,24)]
    check=rows[1]
    vals=[]
    for angle in (.02,.2,.6):
        observed=exact_modulated(6,.1,angle)
        approx=.25*6**4*angle**2*check["transverse_kernel_per_site_per_mean_square"]
        vals.append({"amplitude":angle,"finite_det_cost":observed,
                     "quadratic_prediction":approx,"finite_over_quadratic":observed/approx})
    assert 0.9998<vals[0]["finite_over_quadratic"]<1.0001
    return {"finite_holonomy_and_local_response":rows,"finite_modulated_link_tests":vals}


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return bool(np.isclose(a,b,rtol=2e-8,atol=3e-10))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    path=HERE/"independent_results.json"
    res=run()
    if args.check:
        assert compare(res,json.loads(path.read_text(encoding="utf8")))
        print("3387 winding and finite spatial perturbation verified")
    else:
        path.write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")
