"""Finite four-orbital wire, variable site clocks and an unconstrained complex pair saddle."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np


DIR=Path(__file__).resolve().parent
SITES=8
ORBITALS=4
SIZE=SITES*ORBITALS


def wire():
    src=json.loads((DIR.parent/"../archive_3387_3421/3417/results.json").read_text(encoding="utf-8"))[-1]["root"]
    angle=src["angle"]
    t=np.roll(np.eye(SITES),1,axis=0)
    t3=np.linalg.matrix_power(t,3)
    k=-1j*(np.cos(angle)*(t-t.T)-np.sin(angle)*(t3-t3.T))
    internal=np.diag(np.ones(3),1)+np.diag(np.ones(3),-1)
    mass=src["internal_ratio"]*(np.cos(angle)+np.sin(angle))
    return np.kron(k,np.eye(4))+mass*np.kron(np.diag((-1.)**np.arange(SITES)),internal)


def construct(h,clocks,d):
    oscillator=np.diag(np.repeat(d,ORBITALS))
    a=np.block([[h,oscillator],[oscillator.conj().T,-h]])
    s=np.tile(np.sqrt(np.repeat(clocks,ORBITALS)),2)
    return a,s[:,None]*a*s[None,:]


def solve(g,h,clocks,start):
    def obs(v):
        d=v[:SITES]+1j*v[SITES:]
        _,y=construct(h,clocks,d)
        w,u=np.linalg.eigh(y)
        e=(np.dot(clocks,abs(d)**2)/g-.5*np.sum(abs(w)))/SITES
        sign=(u*np.sign(w))@u.conj().T
        local=np.diag(sign[:SIZE,SIZE:]).reshape(SITES,ORBITALS).sum(axis=1)
        grad=clocks*(2*d/g-local)/SITES
        return float(e),np.r_[grad.real,grad.imag]
    def pack(d):
        return np.r_[d.real,d.imag]
    lo,hi=0.00001,5.
    for _ in range(54):
        mid=(lo+hi)/2
        if obs(pack(np.full(SITES,mid)))[1][:SITES].sum()>0: hi=mid
        else: lo=mid
    uniform=(lo+hi)/2
    shared=obs(pack(np.full(SITES,uniform)))
    x=pack(start)
    inv=np.eye(len(x))
    e,grad=obs(x)
    for _ in range(250):
        if max(abs(grad))<2e-9:
            break
        direction=-(inv@grad)
        for j in range(28):
            dx=direction*2.**(-j)
            en,gn=obs(x+dx)
            if en <= e+1e-4*np.dot(grad,dx)+1e-15: break
        else: raise ArithmeticError("line search failed")
        dg=gn-grad
        den=np.dot(dx,dg)
        if den>1e-20:
            m=np.eye(len(x))-np.outer(dx,dg)/den
            inv=m@inv@m.T+np.outer(dx,dx)/den
        x+=dx
        e,grad=en,gn
    assert max(abs(grad))<1e-8
    chosen=x[:SITES]+1j*x[SITES:]
    return e,chosen,{"best_spatially_constant_amplitude":uniform,
            "energy_per_site_best_constant_field":shared[0],
            "max_local_gradient_at_that_constant":max(abs(shared[1])),
            "max_local_gradient_after_release":max(abs(grad))}


def compute():
    h=wire()
    hval,hvec=np.linalg.eigh(h)
    gc=2*SITES/np.sum(1/abs(hval))
    g=1.1*gc
    lo,hi=0.,3.
    for _ in range(58):
        mid=(lo+hi)/2
        if np.sum(1/np.sqrt(hval*hval+mid**2))/(2*SITES)>1/g:
            lo=mid
        else: hi=mid
    delta=(lo+hi)/2
    xval=np.sqrt(hval*hval+delta**2)
    xx=(hvec*xval)@hvec.conj().T
    lower=delta**2/g-sum(xval)/SITES
    clocks=np.array([.62,1.31,.84,1.18,.76,1.35,.93,1.01])
    assert abs(clocks.mean()-1)<1e-14
    theta=np.array([.4,-.5,.7,-.1,-.3,.2,.1,-.4])
    items=[]
    for nn in (np.ones(SITES),clocks):
        starts=[np.full(SITES,delta,dtype=complex),delta*np.linspace(.7,1.4,SITES)*np.exp(1j*theta)]
        xs=[solve(g,h,nn,d) for d in starts]
        assert abs(xs[0][0]-xs[1][0]) < 1e-12
        e,d,summary=xs[-1]
        normalized=d*np.exp(-1j*np.angle(np.sum(d)))
        assert max(abs(normalized.imag))<3e-7
        a,y=construct(h,nn,d)
        nn_orb=np.diag(np.repeat(nn,ORBITALS))
        nfull=np.kron(np.eye(2),nn_orb)
        xfull=np.kron(np.eye(2),xx)
        equal_res=np.linalg.norm(a@nfull@a-xfull@nfull@xfull)
        comm=lambda u:np.linalg.norm(nn_orb@u-u@nn_orb)**2
        assert comm(h)+1e-10>=comm(xx)
        items.append({"clocks":nn.tolist(),"aligned_real_fields":normalized.real.tolist(),
                      "energy_per_site_released":e,"excess_over_joint_lower_bound":e-lower,
                      "equal_gram_residual_Frobenius":equal_res,
                      "HS_commutator_h_squared":comm(h),"HS_commutator_X_squared":comm(xx),
                      **summary})
    assert abs(items[0]["excess_over_joint_lower_bound"])<1e-12
    assert items[1]["energy_per_site_best_constant_field"]-items[1]["energy_per_site_released"]>1e-6
    return {"wire_sites":SITES,"orbital_count":ORBITALS,"transverse_arms":"off",
            "g_c_of_this_wire":gc,"g":g,"positive_uniform_gap":delta,
            "joint_minimum_per_site":lower,"preparations":items}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    elif isinstance(a,str): assert a==b
    else: assert math.isclose(a,b,rel_tol=2e-6,abs_tol=5e-7)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    data=compute()
    path=DIR/"independent_results.json"
    if cli.parse_args().check:
        compare(data,json.loads(path.read_text(encoding="utf-8")))
        print("3447 independent finite budget and complex gap release verified")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
