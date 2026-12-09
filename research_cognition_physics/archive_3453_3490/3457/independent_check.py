"""Pump and Schwarzschild bending at the same far-field mass and impact parameter."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def optics(z,model):
    if model=="pump":
        return (1-z)**-2,2/(1-z)
    return (1+z/2)**3/(1-z/2),1.5/(1+z/2)+.5/(1-z/2)


def angle(eps,model,order=64):
    x,weight=np.polynomial.legendre.leggauss(order)
    rays=np.sin(np.pi*(x+1)/4)
    # u=b/r; w=u/n(eps*u)=sin(s). Only the exterior, weak-deflection branch.
    lo=np.zeros_like(x)
    hi=2*np.ones_like(x)
    for _ in range(55):
        u=(lo+hi)/2
        index,_=optics(eps*u,model)
        above=u/index>rays
        hi=np.where(above,u,hi)
        lo=np.where(above,lo,u)
    z=eps*(lo+hi)/2
    _,gradient=optics(z,model)
    return np.pi/2*np.sum(weight*z*gradient/(1-z*gradient))


def lattice_ray(eps,p,cutoff,steps,theta,linear=False):
    co,si=math.cos(theta),math.sin(theta)
    def form(k):
        if linear:
            return k,1.
        return 2*(co*math.sin(k)-si*math.sin(3*k)),2*(co*math.cos(k)-3*si*math.cos(3*k))
    end=math.atan(cutoff)
    # Start on a parallel ray at finite x=-cutoff*b; keep the prescribed energy.
    initial_n=1-eps/math.hypot(1,cutoff)
    target=form(p)[0]/initial_n**2
    px=p
    for _ in range(5):
        f,fp=form(px)
        px-=(f-target)/fp
    state=(math.cos(end),px,0.)
    def rhs(s,state):
        w,px,py=state
        sn,cs=math.sin(s),math.cos(s)
        radius=math.hypot(sn,w)
        n=1-eps*cs/radius
        fx,vx=form(px)
        fy,vy=form(py)
        gx=fx*vx
        slope=fy*vy/gx
        factor=-2*eps*(fx*fx+fy*fy)/(n*gx*radius**3)
        return ((slope-w*sn)/cs,factor*sn,factor*w)
    def increment(y,k,dt):
        return tuple(a+dt*b for a,b in zip(y,k))
    step=2*end/steps
    for j in range(steps):
        s=-end+j*step
        a=rhs(s,state)
        b=rhs(s+step/2,increment(state,a,step/2))
        c=rhs(s+step/2,increment(state,b,step/2))
        d=rhs(s+step,increment(state,c,step))
        state=tuple(v+step*(aa+2*bb+2*cc+dd)/6 for v,aa,bb,cc,dd in zip(state,a,b,c,d))
    w,px,py=state
    fx,vx=form(px)
    fy,vy=form(py)
    n=1-eps*math.cos(end)/math.hypot(math.sin(end),w)
    assert abs(n*n*math.hypot(fx,fy)/form(p)[0]-1)<2.e-10
    return -math.atan2(fy*vy,fx*vx)


def calculate():
    mat=json.loads((HERE/"../../archive_3387_3421/3417/results.json").read_text(encoding="utf8"))[-1]["root"]
    data=json.loads((HERE/"../3453/results.json").read_text(encoding="utf8"))
    theta=mat["angle"]
    c=2*(math.cos(theta)-3*math.sin(theta))
    analytic={"pump":5*math.pi,"schwarzschild":15*math.pi/4}
    rows=[]
    for e in [.005,.002,.001,.0001]:
        results={}
        for model,second in analytic.items():
            full=angle(e,model)
            assert abs(full-angle(e,model,40))<2e-13
            # Oppositely signed sources isolate even terms without subtracting the leading term.
            even=(full+angle(-e,model))/(2*e*e)
            if e==.0001:
                assert abs(even-second)<5.e-6
            results[model]={"deflection":full,"even_coefficient":even,"second_order":4*e+second*e*e}
        rows.append({"A_over_b":e,"models":results})
    e=.002
    b=1.e6
    A=e*b
    contrast=(analytic["pump"]-analytic["schwarzschild"])*e*e
    xscreen=.005
    # x K_1(x)=integral exp(-sqrt(y^2+x^2))dy after an integration by parts.
    # Put y=x*sinh(t), then integrate x*cosh(t)*exp(-x*cosh(t)).
    def screened_ratio(order):
        nodes,wt=np.polynomial.legendre.leggauss(order)
        end=math.acosh(48/xscreen)
        t=end*(nodes+1)/2
        return xscreen*end/2*np.sum(wt*np.cosh(t)*np.exp(-xscreen*np.cosh(t)))
    # The formula above gives x*integral cosh(t) exp(-x cosh(t)) dt = x K1(x).
    screen=screened_ratio(64)
    assert abs(screen-screened_ratio(40))<2e-11
    rays=[]
    for p in [.01,.04]:
        v=2*(math.cos(theta)*math.cos(p)-3*math.sin(theta)*math.cos(3*p))
        near=lattice_ray(e,p,512,4096,theta)
        far=lattice_ray(e,p,2048,16384,theta)
        first_shift=4*e*((c/v)**2-1)
        # Reversing the source in a matched control cancels the entire first-order lattice term.
        opposite=lattice_ray(-e,p,2048,16384,theta)
        rays.append({"incoming_axis_momentum":p,"finite_distance_angles":[near,far],
                     "linear_lattice_shift":first_shift,"relative_to_second_order_contrast":first_shift/contrast,
                     "even_extracted_coefficient":(far+opposite)/(2*e*e)})
    exact=angle(e,"pump")
    shorter=lattice_ray(e,.01,1024,8192,theta,linear=True)
    longer=lattice_ray(e,.01,2048,16384,theta,linear=True)
    linear=2*longer-shorter
    assert abs(linear-exact)<1.e-8
    return {"calibration":{"A":A,"b":b,"A_over_b":e,"raw_geometric_contrast":contrast,
                           "maximum_fractional_A_or_b_error_for_one_full_contrast":contrast/(4*e)},
            "soft_integrals":rows,"independent_continuum_shoot_extrapolated":linear,
            "continuum_shoot_at_1024_and_2048_b":[shorter,longer],"continuum_full_integral":exact,
            "two_ended_real_band":rays,
            "screening":{"b_over_lambda":xscreen,"required_lambda_sites":b/xscreen,
                         "linear_deflection_ratio":screen,"shift_over_contrast":4*e*(screen-1)/contrast,
                         "max_fraction_of_filled_massive_reference":
                            data["total_massless_gradient"]/data["integration"][-1]["filled_two_mass_bulk_second"]
                            /(b/xscreen)**2}}


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=2e-12)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    out=HERE/"independent_results.json"
    result=calculate()
    if p.parse_args().check:
        assert matches(result,json.loads(out.read_text(encoding="utf8")))
        print("3457 independent spherical lens, lattice rays and screening verified")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
