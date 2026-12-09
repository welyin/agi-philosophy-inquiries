"""Smooth self-bound pair, finite cyclic drive, all three bound states and net source work."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
T=8*math.pi
ETA=.01


def bound(x):
    s=1/np.cosh(x)
    u=np.tanh(x)
    return np.stack((math.sqrt(15)/4*s**3, math.sqrt(15)/2*s*s*u,
                     math.sqrt(3)/4*s*(5*u*u-1)))


def physical_potential(x,logn):
    n=math.exp(logn)
    r=math.sqrt(n)*x
    v=-12*n/np.cosh(r)**2
    return v,v*(1-r*np.tanh(r))


def pulse(t,frequency):
    a=math.pi/T
    amp=math.sin(a*t)**2
    f=amp*math.cos(frequency*t)
    df=a*math.sin(2*a*t)*math.cos(frequency*t)-frequency*amp*math.sin(frequency*t)
    return ETA*f,ETA*df


def static_checks():
    x,w=np.polynomial.legendre.leggauss(320)
    x,w=x*20,w*20
    states=bound(x)
    assert np.max(abs((states*w)@states.T-np.eye(3)))<7e-13
    _,op=physical_potential(x,0.)
    transitions=(states*w)@(op*states[0])
    assert np.max(abs(transitions-[-9.,0.,math.sqrt(5)]))<2e-11
    derivative=(36*np.tanh(x)+12*x*(1-3*np.tanh(x)**2))/np.cosh(x)**2
    prob_budget=float(w@(states[0]**2*op**2)-81-5)
    energy_budget=float(w@(states[0]**2*derivative**2)-40)
    # On omega>=9 the Hann carrier at eight is separated by at least one.
    a=2*math.pi/T
    def side(x):
        return a*a/(x*(x*x-a*a))
    fourier_bound=(side(1.)+side(17.))/2
    return dict(diagonals_and_transitions_from_ground=list(transitions),
                continuum_strength=prob_budget,continuum_first_moment=energy_budget,
                continuum_probability_order_eta2_upper=(ETA*fourier_bound)**2*prob_budget,
                continuum_work_order_eta2_upper=(ETA*fourier_bound)**2*energy_budget,
                resonant_probability_order_eta2=5*(ETA*T/4)**2)


def run(length,nx,steps,frequency):
    dx=length/nx
    x=(np.arange(nx)-nx//2)*dx
    k=2*np.pi*np.fft.fftfreq(nx,dx)
    states=bound(x)*math.sqrt(dx)
    psi=states[0].copy().astype(complex)
    step=T/steps
    drift=np.exp(-1j*step*k*k)
    supplied=recovered=unscaled_supplied=unscaled_recovered=0.
    boundary=0.
    for j in range(steps):
        n,dn=pulse((j+.5)*step,frequency)
        v,op=physical_potential(x,n)
        kick=np.exp(-.5j*step*v)
        old=np.abs(psi)**2
        psi=kick*np.fft.ifft(drift*np.fft.fft(kick*psi))
        new=np.abs(psi)**2
        work=step*dn*float(op@((old+new)/2))
        supplied+=max(0.,work)
        recovered+=max(0.,-work)
        unscaled=-9*math.exp(n)*dn*step
        unscaled_supplied+=max(0.,unscaled)
        unscaled_recovered+=max(0.,-unscaled)
        boundary=max(boundary,float(np.sum(new[abs(x)>.45*length])))
    ps=abs(states@psi)**2
    energy=float(np.sum(abs(np.fft.fft(psi))**2*k*k)/nx + (-12/np.cosh(x)**2)@(abs(psi)**2))
    net=energy+9
    return dict(frequency=frequency,steps=steps,box=length,points=nx,
                P0=ps[0],Podd=ps[1],Peven2=ps[2],Pcontinuum=max(0.,1-float(sum(ps))),
                Wnet=net, W_continuum=net-5*ps[1]-8*ps[2],positive_source_work=supplied,
                recovered_source_work=recovered,integrated_work=supplied-recovered,
                rescale_only_positive_source_work=unscaled_supplied,
                rescale_only_recovered_source_work=unscaled_recovered,max_boundary_probability=boundary)


def calculate():
    cases=[]
    for frequency in (8.,5.):
        fine=run(256,2048,24576,frequency)
        coarse=run(256,2048,12288,frequency)
        larger=run(320,2560,24576,frequency)
        assert abs(fine["Wnet"]-coarse["Wnet"])<7e-5
        assert abs(fine["Wnet"]-larger["Wnet"])<1e-7
        assert abs(fine["integrated_work"]-fine["Wnet"])<1e-4
        cases.append(dict(fine=fine,coarse=coarse,larger=larger))
    return dict(units="hbar=2 mu=range=1",pulse_duration=T,log_rate_peak_parameter=ETA,
                static=static_checks(),finite_cycles=cases)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=1e-7,abs_tol=2e-10),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=calculate()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3556 two particles in a smooth relative well: bound lines, continuum and source cycle verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
