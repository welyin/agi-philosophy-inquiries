"""Physical bond tractions versus orbital magnetization on an embedded open lattice."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"independent_inputs.json").read_bytes())


def slices(delta):
    if delta>0:
        return slice(None,-delta),slice(delta,None)
    if delta<0:
        return slice(-delta,None),slice(None,delta)
    return slice(None),slice(None)


def packet(x,y,width,boost,chirality):
    psi=(x+1j*chirality*y)*np.exp(-(x*x+y*y)/(4*width**2)+1j*boost*x)
    return psi/np.linalg.norm(psi)


def responses(x,y,psi,axis,diag,gamma,kicks):
    mu=0.
    deriv=0.
    finite=np.zeros(len(kicks))
    remainder=np.zeros(len(kicks))
    for dx,dy,t in [(1,0,axis),(0,1,axis),(1,1,diag),(1,-1,diag)]:
        xi,xf=slices(dx)
        yi,yf=slices(dy)
        origin=(xi,yi)
        end=(xf,yf)
        cross=psi[end].conj()*psi[origin]
        area=(x[origin]*dy-y[origin]*dx)/2
        # H_end,origin = -t exp(i B area). F = -dH/du.
        mu+=2*np.real(1j*t*area*cross).sum()
        dt=t*gamma*2*dx*dy/(dx*dx+dy*dy)
        phase=(x[end]**2-y[end]**2)-(x[origin]**2-y[origin]**2)
        deriv+=(-4*dt/16*cross.imag*phase).sum()
        for j,k in enumerate(kicks):
            finite[j]+=(-4*dt*cross.imag*np.sin(k*phase)/(16*k)).sum()
            remainder[j]+=(abs(dt)*abs(cross.imag)*abs(phase)**3*k*k/24).sum()
    assert np.all(abs(finite-deriv)<=remainder+3e-13)
    return {"magnetic_moment":mu,"weak_traction_moment":deriv,
            "finite_traction_moments":finite.tolist(),"finite_minus_weak_bounds":remainder.tolist()}


def compute():
    a=CFG["half_width"]
    x,y=np.meshgrid(np.arange(-a,a+1),np.arange(-a,a+1),indexing="ij")
    primary=CFG["axis_hopping"]
    diag=CFG["diagonal_hopping"]
    variants={"axis_only":(primary,0,2),"diagonal_equal_slope":(0,diag,2),
              "mixed_soft_matched":(primary,diag,primary/diag+2)}
    table={}
    for kind,params in variants.items():
        array=[]
        for width in CFG["widths"]:
            for boost in (0.,.8):
                psi=packet(x,y,width,boost,1)
                row=responses(x,y,psi,*params,CFG["kick_strengths"])
                if kind=="diagonal_equal_slope":
                    assert abs(row["magnetic_moment"]-row["weak_traction_moment"])<1e-12
                if kind=="axis_only":
                    assert row["weak_traction_moment"]==0 and row["magnetic_moment"]>0
                array.append({"width":width,"boost":boost,**row})
        table[kind]=array
    # The linkwise proof applies also to a localized state with complex, nonsymmetric amplitudes.
    rng=np.random.default_rng(3518)
    psi=(rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))*np.exp(-(x**2+y**2)/16)
    row=responses(x,y,psi/np.linalg.norm(psi),0,diag,2,CFG["kick_strengths"])
    assert abs(row["weak_traction_moment"]-row["magnetic_moment"])<1e-12
    table["irregular_wavepacket"]=row
    return table


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=2e-10,rel_tol=2e-8)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    data=compute()
    path=HERE/"independent_results.json"
    if check:
        assert close(data,json.loads(path.read_bytes()))
        print("3518 finite Peierls links, exact all-state matching and pulse-width remainder checked")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
