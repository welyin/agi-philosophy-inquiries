"""Rational enclosures for a mobile three-terminal shared-channel cluster on the infinite lattice."""
import argparse
import json
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def dimer_lower(n):
    i,j=np.meshgrid(np.arange(-n,n+1),np.arange(-n,n+1),indexing="ij")
    radii=i*i+j*j
    r2=radii/16.
    surface=(1-np.sqrt(1+4*r2*np.exp(1-r2)))/2
    t=np.exp(15/32)
    def lap(v):
        u=np.zeros_like(v)
        d=v[1:,:]-v[:-1,:]
        u[1:,:]+=d
        u[:-1,:]-=d
        d=v[:,1:]-v[:,:-1]
        u[:,1:]+=d
        u[:,:-1]-=d
        return u
    # Floats choose a positive test vector. Only the following exact inequalities certify it.
    v=np.ones_like(surface)
    for _ in range(1600):
        v-=(2*t*lap(v)+surface*v)/30
        v/=v.max()
    p=np.rint(10**9*v).astype(np.int64)
    assert np.all(p>0)
    l=lap(p)
    floor=-F(17,50)
    lo=(1+F(15,32*512))**512
    hi=(1-F(15,32*512))**(-512)
    assert F(1597,1000)<lo<hi<F(1599,1000)
    bound_exp={}
    min_margin=100.
    for d,ff,ll in zip(radii.flat,p.flat,l.flat):
        d=int(d)
        z=F(d,16)
        if d not in bound_exp:
            bound_exp[d]=(1-(1-z)/64)**(-64)
        eq=2*(F(1597,1000) if ll>=0 else F(1599,1000))*F(int(ll),int(ff))
        rhs=1+2*(eq-floor)
        margin=rhs**2-1-4*z*bound_exp[d]
        assert rhs>0 and margin>=0
        min_margin=min(min_margin,float(margin))
    # For r>=4 the function r^2 exp(1-r^2) is decreasing.
    exterior=16*(1+F(15,64))**(-64)
    assert 1+4*exterior <= (1-2*floor)**2
    return {"dimer_all_momenta_lower":float(floor),"dimer_min_rational_squared_margin":min_margin}


def trimer_upper(n,ws,wp):
    i,j=np.meshgrid(np.arange(-n,n+1),np.arange(-n,n+1),indexing="ij")
    d=i*i+j*j
    f=np.rint(10000*np.exp(-d/(32*ws**2))).astype(np.int64)
    g=np.rint(10000*np.exp(-d/(32*wp**2))).astype(np.int64)
    vec=np.stack([i*g,j*g])
    normf=int((f*f).sum())
    normp=int((vec*vec).sum())
    c=F(13,80)
    norm=normf**2+2*c*c*normp*normf
    diff=12*norm
    for a in (0,1):
        if a==1:
            f0=f.T
            p0=vec.transpose(0,2,1)
        else:
            f0,p0=f,vec
        aa=int((f0[1:]*f0[:-1]).sum())
        bb=int((p0[:,1:]*p0[:,:-1]).sum())
        diff-=2*(2*aa*normf+aa**2+2*c*c*(bb*normf+aa*normp+aa*bb))
    assert diff>0
    radial=defaultdict(int)
    for dd,ff,gg in zip(d.flat,f.flat,g.flat):
        if dd<=576:
            radial[int(dd)]+=int(ff)*int(gg)*int(dd)
    coupling=sum(F(weight,4)*(1+(1-F(dd,16))/128)**64 for dd,weight in radial.items())
    energy=(F(1599,1000)*diff+2*c*c*normp*normf-4*c*normf*coupling)/norm
    assert energy < -F(39,100)
    return {"trimer_rational_energy_upper":float(energy),"trial_p_population":float(2*c*c*normp*normf/norm)}


def compute(cfg):
    data=dimer_lower(cfg["neumann_half_width"])
    data.update(trimer_upper(cfg["trial_half_width"],cfg["trial_scalar_width"],cfg["trial_vector_width"]))
    data["certified_dissociation_gap_lower"]=data["dimer_all_momenta_lower"]-data["trimer_rational_energy_upper"]
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    row=compute(json.loads((HERE/"inputs.json").read_bytes()))
    dst=HERE/"results.json"
    if p.parse_args().check:
        old=json.loads(dst.read_bytes())
        for k,v in row.items():
            np.testing.assert_allclose(v,old[k],rtol=1e-8,atol=1e-10)
    else:
        dst.write_text(json.dumps(row,indent=2)+"\n",encoding="utf8")
