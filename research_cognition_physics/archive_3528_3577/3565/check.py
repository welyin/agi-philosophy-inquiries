"""Clamped translated trap vs two mobile partners with the same local hopping and binding law."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def shape(x,cut,width):
    radius=np.abs(x)
    y=np.clip((radius-cut)/width,0.,1.)
    # Integral of r*(1-3y^2+2y^3); potential is constant beyond cut+width.
    extension=width*(cut*(y-y**3+0.5*y**4)+width*(y**2/2-0.75*y**4+0.4*y**5))
    potential=np.minimum(radius,cut)**2/2+extension
    force=x*(1-3*y*y+2*y**3)
    return potential,force


def eig(x,hop,k,center,cut,width):
    v=np.diag(k*shape(x-center,cut,width)[0])
    off=-hop*np.ones(x.size-1)
    return np.linalg.eigh(v+np.diag(off,1)+np.diag(off,-1))


def clamped(x,t,k,u,cut,width):
    e,v=eig(x,t,k,u,cut,width)
    f=v[:,1:].T@(k*shape(x-u,cut,width)[1]*v[:,0])
    return (
        float(2*np.sum(abs(f)**2/(e[1:]-e[0])**3)),float(e[0]))


def data(k,n,mesh,q,cut,width):
    x=np.arange(-n,n+1,dtype=float)
    t=1.
    samples=np.array([clamped(x,t,k,u,cut,width) for u in np.arange(mesh)/mesh])
    msite,e0=clamped(x,t,k,0.,cut,width)
    mhalf,eh=clamped(x,t,k,0.5,cut,width)
    en,states=eig(x,2*t,k,0,cut,width)
    relative=states[:,0]
    shift=2*np.dot(relative[1:],relative[:-1])
    pairmass=2/(t*shift)
    ep,vp=eig(x,2*t*np.cos(q/2),k,0.,cut,width)
    prepared=relative*np.exp(1j*q*x/2)
    probabilities=abs(vp.T@prepared)**2
    line=ep[0]-en[0]
    work=np.dot(probabilities,ep-en[0])
    np.testing.assert_allclose(work,t*(1-np.cos(q))*shift,atol=2e-12)
    small=.002
    low=eig(x,2*t*np.cos(small/2),k,0.,cut,width)[0][0]
    np.testing.assert_allclose(2*(low-en[0])/small**2,1/pairmass,rtol=5e-6,atol=1e-8)
    return {"clamped_site_mass":msite,"clamped_half_site_mass":mhalf,
            "clamped_spatial_mean_mass":float(samples[:,0].mean()),
            "pinning_half_minus_site":eh-e0,"two_mobile_band_mass":pairmass,
            "clamped_mean_plus_free_partner_over_mobile":(samples[:,0].mean()+0.5)/pairmass,
            "kick_ground_branch_probability":probabilities[0],"kick_bound_branch_energy_shift":line,
            "kick_total_work":work,"kick_internal_energy_above_lowest_final_branch":work-line,
            "one_free_carrier_band_mass":0.5}


def compute(cfg):
    result={}
    assert cfg["lattice_spacing"]==cfg["hop"]==cfg["hbar"]==1
    for k in cfg["relative_curvatures"]:
        values=data(k,cfg["half_box"],cfg["centre_mesh"],cfg["withheld_momentum"],cfg["force_full_to"],cfg["force_taper_width"])
        bigger=data(k,cfg["half_box"]+4,cfg["centre_mesh"]*2,cfg["withheld_momentum"],cfg["force_full_to"],cfg["force_taper_width"])
        for key in values:
            np.testing.assert_allclose(values[key],bigger[key],rtol=3e-8,atol=5e-11)
        result[str(k)]=values
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    data=compute(json.loads((HERE/"inputs.json").read_bytes()))
    target=HERE/"results.json"
    if p.parse_args().check:
        saved=json.loads(target.read_bytes())
        for key,row in data.items():
            for label,val in row.items():
                np.testing.assert_allclose(val,saved[key][label],rtol=2e-8,atol=1e-10)
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
