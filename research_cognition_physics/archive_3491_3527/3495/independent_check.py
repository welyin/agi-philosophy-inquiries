"""Actual uniform-flux magnetic cell: tag force, reversed field and occupation of the two return rails."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np


HERE=Path(__file__).resolve().parent
GAMMA=1.8907914097736283
SIG=np.array([1.,-1.,0.])


def rates(u,power,axes):
    sign=SIG[list(axes)]
    scale=np.exp(sign*u)
    j=np.exp(-GAMMA*(scale-1))
    dj=-GAMMA*sign*scale*j
    w=j**power
    return j,dj,w,power*w*dj/j


def expansion(m,u,power,axes,delta):
    j,dj,w,dw=rates(u,power,axes)
    r=1 if delta is None else delta/(delta+m)
    a=j*j/m+r*w
    da=2*j*dj/m+r*dw
    c=np.prod(j)/m+r*np.sqrt(np.prod(w))
    dc=np.prod(j)*sum(dj/j)/m + .5*r*np.sqrt(np.prod(w))*sum(dw/w)
    orbit=np.sqrt(np.prod(a))
    # Stable difference from the exact Cauchy determinant.
    det=r/m*(j[0]*math.sqrt(w[1])-j[1]*math.sqrt(w[0]))**2
    emin=.5*det/(orbit+c)
    lower_force=-.5*(.5*orbit*sum(da/a)-dc)
    return dict(ground_shift_over_absB=emin, ground_force_over_absB=lower_force,
                polarization_split_per_absB=c, orbital_spacing_per_absB=orbit,
                g_over_2=c/orbit)


def magnetic_matrices(length,hand,m,u,power,axes,sector):
    field=hand*2*np.pi/length
    phase=field*np.arange(length)
    ident=np.eye(length)
    t=np.roll(ident,-1,axis=0)
    d=(t-t.T)/2
    p=np.diag(np.sin(phase))
    ci=ident-(t+t.T)/2
    cj=np.diag(1-np.cos(phase))
    # Real gauge for the lower two-spinor. Spin-normal signs follow the oriented links.
    journal=(d@p-p@d)/2
    j,dj,w,dw=rates(u,power,axes)
    def parts(j,pw,cross):
        base=pw[0]*ci+pw[1]*cj
        mixed=cross*journal
        return base+sector*mixed,base-sector*mixed,j[0]*d+sector*j[1]*p
    root=math.sqrt(np.prod(w))
    return parts(j,w,root),parts(dj,dw,.5*root*sum(dw/w))


def root_psd(a):
    e,v=np.linalg.eigh(a)
    assert e[0]>-1e-12
    return (v*np.sqrt(np.maximum(e,0)))@v.T


def solve_sector(n,hand,m,u,power,axes,sector,delta):
    (wp,wn,h),(dwp,dwn,dh)=magnetic_matrices(n,hand,m,u,power,axes,sector)
    ident=np.eye(n)
    if delta is None:
        matrix=np.block([[m*ident+wp,h],[h.T,-m*ident-wn]])
    else:
        # Singular-value compression keeps all active singular directions and both actual detuning signs.
        vp=root_psd(delta*wp)
        vn=root_psd(delta*wn)
        z=np.zeros_like(h)
        matrix=np.block([[m*ident,h,vp,z],[h.T,-m*ident,z,vn],
                         [vp,z,-delta*ident,z],[z,vn,z,delta*ident]])
    energies,vectors=np.linalg.eigh(matrix)
    which=np.where(energies>0)[0][0]
    e=energies[which]
    v=vectors[:,which]
    upper,lower=v[:n],v[n:2*n]
    p_up_aux=p_low_aux=0.
    rp=rn=1.
    if delta is not None:
        rp=delta/(e+delta)
        rn=delta/(delta-e)
        p_up_aux=np.linalg.norm(v[2*n:3*n])**2
        p_low_aux=np.linalg.norm(v[3*n:])**2
        assert abs(p_up_aux-delta*(upper@wp@upper)/(delta+e)**2)<1e-13
    slope=rp*(upper@dwp@upper)-rn*(lower@dwn@lower)+2*(upper@dh@lower)
    return e,-slope,p_up_aux,p_low_aux


def sample(n,m,u,power,axes,delta,reverse=False):
    b=2*math.pi/n
    analytic=expansion(m,u,power,axes,delta)
    values=[solve_sector(n,1,m,u,power,axes,s,delta) for s in (-1,1)]
    idx=int(np.argmin([v[0] for v in values]))
    e,force,ap,an=values[idx]
    other=values[1-idx]
    result=dict(cells=n, mass=m,strain=u,axes=axes,power=power,
                auxiliary_gap=delta if delta is not None else "projected", flux=b,
                limiting=analytic, selected_sector=(-1,1)[idx], selected_energy=e,
                ground_shift_over_absB=(e-m)/b, ground_force_over_absB=force/b,
                spin_split_over_absB=(other[0]-e)/b,
                aux_low_rail=ap,aux_high_rail=an, upper_branch_aux_total=other[2]+other[3])
    if reverse:
        # Keep physical preparation labels and reverse the actual field; lowest sector changes.
        neg=solve_sector(n,-1,m,u,power,axes,-(-1,1)[idx],delta)
        result["reverse_errors"]=[abs(a-b) for a,b in zip((e,force,ap,an),neg)]
        assert max(result["reverse_errors"])<1e-11
        dh=2e-4
        pm=[solve_sector(n,1,m,u+sign*dh,power,axes,(-1,1)[idx],delta)[0] for sign in (-1,1)]
        result["free_energy_slope_check"]=abs(force+(pm[1]-pm[0])/(2*dh))
        assert result["free_energy_slope_check"]<2e-7
    return result


def calc():
    out=[]
    for axes in ((0,1),(2,0)):
        for power in (1,2):
            for n in (64,192,512):
                out.append(sample(n,.8,.25,power,axes,None,n==64))
            for gap in (12.,48.):
                out.append(sample(64,.8,.25,power,axes,gap,gap==12))
    for power in (1,2):
        out.append(sample(128,.25,.12,power,(0,1),12.))
    return out


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,(list,tuple)):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    if isinstance(x,str): return x==y
    return math.isclose(x,y,rel_tol=2e-7,abs_tol=3e-10)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    check=p.parse_args().check
    data=calc()
    path=HERE/"independent_results.json"
    if check:
        assert close(data,json.loads(path.read_bytes()))
        print("3495 independent OK: Landau ground force, reversed field and explicit auxiliary occupations")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
