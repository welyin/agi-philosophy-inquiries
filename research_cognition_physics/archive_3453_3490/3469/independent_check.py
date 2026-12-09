"""A noncommuting local clock with opposite static and finite-flight signs."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np

BASE=Path(__file__).resolve().parent


def real_space(n,q,p,times):
    sites=np.arange(n)
    c=np.cos(q*sites)
    d=c-np.roll(c,-1)
    read=np.cos(q*sites+p["phase"])
    a=np.r_[c,p["dipole"]*d]/2
    b=np.r_[(-1+1j*p["quadrature"])*read,(p["opt_x"]+1j*p["opt_y"])*read]/2
    one=np.eye(n)
    hop=np.roll(one,1,axis=0)
    h=np.zeros((2*n,2*n))
    h[:n,:n]=p["exchange"]*(one-(hop+hop.T)/2)
    h[n:,n:]=p["opt_gap"]*one
    e,v=np.linalg.eigh(h)
    pvec=v.T@a
    coeff=(v.T@b).conj()*pvec/n
    use=e>1e-10
    assert np.sum(abs(coeff[~use]))<2e-15
    return dict(contact=-2*np.vdot(b,a).imag/n,static=2*np.real(sum(coeff[use]/e[use])),
                steps=[2*np.real(np.sum(coeff[use]*(-np.expm1(-1j*e[use]*t))/e[use])) for t in times],
                m1A=np.vdot(a,h@a).real/n,m1B=np.vdot(b,h@b).real/n)


def measure(n,p):
    q=2*np.pi/n
    acoustic=p["exchange"]*(1-np.cos(q))
    omega=np.array([acoustic,p["opt_gap"]])
    phase=p["phase"]
    z=np.array([(-1-1j*p["quadrature"])*np.cos(phase)/8,
                p["dipole"]*(p["opt_x"]-1j*p["opt_y"])*(np.cos(phase)-np.cos(phase-q))/8])
    a=(acoustic/8+p["opt_gap"]*p["dipole"]**2*(1-np.cos(q))/4)
    b=(acoustic*(1+p["quadrature"]**2)+p["opt_gap"]*(p["opt_x"]**2+p["opt_y"]**2))/8
    contact=-2*z.imag.sum()
    static=2*np.sum(z.real/omega)
    tflight=n/p["test_speed"]
    times=[.01,tflight,np.pi/acoustic]
    steps=[2*np.real(np.sum(z*(-np.expm1(-1j*omega*t))/omega)) for t in times]
    ed=real_space(n,q,p,times)
    for direct,expected in ((ed["contact"],contact),(ed["static"],static),(ed["m1A"],a),(ed["m1B"],b)):
        assert math.isclose(direct,expected,rel_tol=3e-10,abs_tol=2e-12)
    assert np.allclose(ed["steps"],steps,rtol=2e-9,atol=2e-11)
    scale=math.sqrt(a*b)
    for t,response in zip(times,steps):
        assert abs(response-contact*t)<=scale*t*t+1e-12
    assert steps[0]>scale*times[0]**2 and steps[1]>0>static
    fast=omega>=p["test_speed"]*q
    fast_static_abs=2*np.sum(abs(z[fast].real)/omega[fast])
    threshold_bound=2*scale/(p["test_speed"]*q)**2
    assert fast_static_abs<=threshold_bound
    return dict(length=n,q=q,soft_frequency=acoustic,static=static,contact=contact,m1A=a,m1B=b,
                virtual_products=[[v.real,v.imag] for v in z],
                early_time=times[0],early_step=steps[0],early_no_contact_rhs=scale*times[0]**2,
                one_wavelength_time=tflight,one_wavelength_step=steps[1],
                fraction_of_signed_static=steps[1]/static,absolute_fraction_over_q=abs(steps[1]/static)/q,
                half_soft_period_step=steps[2],fast_absolute_static_part=fast_static_abs,
                fast_bound=threshold_bound)


def fixed_number(n,p):
    q=2*np.pi/n
    c=2.
    dipole=clock=2.
    soft=p["exchange"]*(1-np.cos(q))
    sound=2*c*np.sin(q/2)
    t=n/p["test_speed"]
    # Exact spectral products per cell: fixed-density bosons and spring phonons.
    z=-.5,dipole*clock*np.sin(q)/(4*sound)
    chi=2*z[0]/soft+2*z[1]/sound
    response=2*z[0]*(1-np.cos(soft*t))/soft+2*z[1]*(1-np.cos(sound*t))/sound
    ma=soft/2+dipole**2*(1-np.cos(q))/2
    mb=soft/2+clock**2/4
    assert abs(response)<=t*t*np.sqrt(ma*mb)
    return dict(length=n,q=q,exact_contact=0.,static=chi,step_at_one_wavelength=response,
                absolute_fraction_over_q=abs(response/chi)/q,m1A=ma,m1B=mb)


def run():
    p=dict(exchange=.8,opt_gap=1.7,quadrature=.7,dipole=.4,opt_x=.6,opt_y=-.5,phase=math.pi/4,test_speed=1.3)
    ratio=np.pi*p["exchange"]*p["quadrature"]/p["test_speed"]
    return dict(parameters=p,limiting_absolute_flight_fraction_over_q=ratio,
                boxes=[measure(n,p) for n in (16,32,64,128,256)],
                fixed_number_zero_contact=[fixed_number(n,p) for n in (64,128,256,1024)],
                fixed_number_limiting_fraction_over_q=p["exchange"]*(1-np.cos(4*np.pi/p["test_speed"]))/4)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for p,q in zip(a,b): compare(p,q)
    else: assert math.isclose(a,b,rel_tol=3e-9,abs_tol=3e-12),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=run()
    path=BASE/"independent_results.json"
    if args.check:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("PASS 3469 independent")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
