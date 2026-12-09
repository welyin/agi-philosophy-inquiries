"""Finite-duration, conserved out-and-back electric current and a recoil record."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
V=.45
KMIN=.001
KMAX=.1
SUPPORT_MASS=10.
SUPPORT_FREQ=.05
HALVES=[10.,40.,np.pi/SUPPORT_FREQ,2*np.pi/SUPPORT_FREQ,160.,640.]


def rule(order,lo,hi):
    x,w=np.polynomial.legendre.leggauss(order)
    return (lo+hi)/2+(hi-lo)/2*x,w*(hi-lo)/2


def angular_integrals(z,angular_order,time_order):
    mu,w=rule(angular_order,-1,1)
    s,ws=rule(time_order,0,1)
    u=V*np.sin(np.pi*s)
    pos=V*(1-np.cos(np.pi*s))/np.pi
    scalar=2j*np.exp(1j*z[:,None])*np.sin(z[:,None]*(s[None,:]-1))*u*ws
    phase=z[:,None,None]*mu[None,:,None]*pos[None,None,:]
    one=np.einsum("zs,zms->zm",scalar,np.exp(-1j*phase))
    difference=2*np.einsum("zs,zms->zm",scalar,np.cos(phase))
    orient=w*(1-mu**2)
    return abs(difference)**2@orient,abs(one)**2@orient,abs(one)**2@(mu*orient)


def run(h,order):
    z,w=rule(order,KMIN*h,KMAX*h)
    dd,aa,momentum=angular_integrals(z,max(20,order//2),order)
    deco=np.dot(w*z,dd)/(16*np.pi**2)
    energy=np.dot(w*z*z,aa)/(8*np.pi**2*h)
    px=np.dot(w*z*z,momentum)/(8*np.pi**2*h)
    l,wl=rule(max(20,order//2),0,KMIN*h)
    dl,_,_=angular_integrals(l,max(20,order//2),order)
    missing=np.dot(wl*l,dl)/(16*np.pi**2)
    bound=V**2*(KMIN*h)**4/(3*np.pi**4)
    assert missing<=bound+1e-15 and abs(px)<1e-12
    s,ws=rule(order,0,2)
    impulse_ft=-V*np.pi*np.dot(ws,np.cos(np.pi*s)*np.exp(1j*SUPPORT_FREQ*h*s))
    number=abs(impulse_ft)**2/(2*SUPPORT_MASS*SUPPORT_FREQ)
    return dict(half_time=h,max_arm_separation=4*V*h/np.pi,shell_decoherence=deco,
                shell_visibility=np.exp(-deco),emitted_energy_in_shell=energy,
                net_radiation_px=px,omitted_IR_exponent=missing,IR_upper_bound=bound,
                support_quanta=number,support_work=SUPPORT_FREQ*number,
                material_visibility_shell_and_support=np.exp(-deco-2*number))


def direct_test():
    # Separate spacetime integrations on each of the two physical paths.
    s,w=rule(100,0,2)
    mu,weights=rule(32,-1,1)
    z=np.array([.032,1.5,9.12])
    x=V*(1-np.cos(np.pi*s))/np.pi
    u=V*np.sin(np.pi*s)
    right=np.sum(w*u*np.exp(1j*z[:,None,None]*(s-mu[:,None]*x)),axis=2)
    left=np.sum(-w*u*np.exp(1j*z[:,None,None]*(s+mu[:,None]*x)),axis=2)
    answer=abs(right-left)**2@(weights*(1-mu**2))
    assert np.allclose(answer,angular_integrals(z,32,100)[0],atol=2e-13)


def calculate():
    direct_test()
    rows=[run(h,112) for h in HALVES]
    coarse=[run(h,80) for h in HALVES]
    err=max(abs(row[k]-check[k]) for row,check in zip(rows,coarse) for k in row)
    assert err<2e-11
    assert rows[3]["support_quanta"]<1e-20
    assert abs(rows[2]["support_quanta"]-(V*np.pi)**2/(2*SUPPORT_MASS*SUPPORT_FREQ))<1e-12
    return dict(v=V,c=1.,q_squared_U_over_c=1.,soft_shell=[KMIN,KMAX],
                support_mass=SUPPORT_MASS,support_angular_frequency=SUPPORT_FREQ,
                rows=rows,numerical_order_difference=err)


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return float("%.12g"%x) if abs(x)>1e-16 else 0.


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return abs(a-b)<3e-12


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=rounded(calculate())
    path=HERE/"independent_results.json"
    if args.check:
        assert compare(data,json.loads(path.read_text(encoding="utf-8")))
        print("3598 independent check passed")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
