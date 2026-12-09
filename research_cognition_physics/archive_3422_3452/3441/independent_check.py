"""Shoot the BPS string in circumference radius; trace neutral rays between finite stations."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).with_name("independent_results.json")
GAMMA=.035
RO=4.


def step(x,y,p,h,n):
    def rhs(c,logamp,w):
        if c==0:
            return 0.,0.
        scalar=math.exp(logamp)*c**n
        d=1-GAMMA*(n-w*(1-scalar*scalar))
        return (w/d-n)/c, -c*(1-scalar*scalar)/d
    a,b=rhs(x,y,p)
    c,d=rhs(x+h/2,y+h*a/2,p+h*b/2)
    e,f=rhs(x+h/2,y+h*c/2,p+h*d/2)
    g,k=rhs(x+h,y+h*e,p+h*f)
    return y+h*(a+2*c+2*e+g)/6, p+h*(b+2*d+2*f+k)/6


def shoot(amplitude,n,xmax,h,save=False):
    # x in this solver equals the dimensionless *circumference radius*, not proper radius.
    y=math.log(amplitude)
    p=float(n)
    slopes=[1.]
    for j in range(round(xmax/h)):
        x=j*h
        y,p=step(x,y,p,h,n)
        x=(j+1)*h
        scalar=math.exp(y)*x**n
        if scalar>1.: return 1.,slopes
        if p<0.: return -1.,slopes
        if save:
            slopes.append(1-GAMMA*(n-p*(1-scalar*scalar)))
    return p-math.sqrt(2)*xmax*(1-scalar),slopes


def profile(n,xmax,h):
    lo,hi=.01,2.
    assert shoot(lo,n,xmax,h)[0]<0<shoot(hi,n,xmax,h)[0]
    for _ in range(55):
        mid=(lo+hi)/2
        if shoot(mid,n,xmax,h)[0]>0:
            hi=mid
        else:
            lo=mid
    amp=(lo+hi)/2
    residual,slopes=shoot(amp,n,xmax,h,True)
    assert len(slopes)==round(xmax/h)+1 and abs(residual)<1e-5
    values=np.array(slopes)
    assert min(values)>=1-GAMMA*n-1e-14 and max(values)<=1+1e-14
    return amp, np.arange(len(values))*h, values


def ray(n,e,impact,grid,slopes,order):
    p,w=np.polynomial.legendre.leggauss(order)
    end=math.sqrt(RO**2-impact**2)
    chord=(p+1)*end/2
    R2=impact**2+chord**2
    # v_Higgs=1; physical circumference radius R corresponds to e*R in the ODE.
    rate=np.interp(e*np.sqrt(R2),grid,slopes)
    sweep=float(end*np.sum(w*impact/(R2*rate)))
    t=float(end*np.sum(w/rate))
    cone=1-GAMMA*n
    flat_sweep=2*math.acos(impact/RO)
    deviation=flat_sweep-cone*sweep
    assert -1e-12<deviation<(1-cone)*flat_sweep+1e-12
    assert 2*end-1e-12<t<2*end/cone+1e-12
    return {"e":e,"impact_circumference_radius":impact,"return_azimuth_radian":sweep,
            "developed_angle_missing_relative_to_exterior_cone":deviation,
            "station_clock_null_round_trip_with_retroreflection":2*t,
            "massive_half_speed_onboard_one_way_proper_time":t*math.sqrt(1-.5**2)/.5}


def compute():
    rows=[]
    for n in (1,2):
        meshes=[]
        runs=[]
        for xmax,h,order in ((10.,.008,96),(12.,.004,160)):
            amp,grid,slopes=profile(n,xmax,h)
            meshes.append({"circumference_cutoff":xmax,"circumference_step":h,"gauss_order":order,
                           "scalar_origin_coefficient":amp})
            runs.append([ray(n,e,impact,grid,slopes,order) for e in (1.,2.) for impact in (.5,1.,2.)])
        da=max(abs(x["return_azimuth_radian"]-y["return_azimuth_radian"]) for x,y in zip(*runs))
        dt=max(abs(x["station_clock_null_round_trip_with_retroreflection"]-
                   y["station_clock_null_round_trip_with_retroreflection"]) for x,y in zip(*runs))
        assert da<3e-6 and dt<8e-6
        rows.append({"abs_winding":n,"asymptotic_slope":1-n*GAMMA,"profile_checks":meshes,
                     "max_change_in_azimuth":da,"max_change_in_echo_time":dt,"rays":runs[1]})
    return {"gamma":GAMMA,"higgs_v":1.,"finite_station_circumference_over_2pi":RO,"runs":rows}


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x: compare(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for u,v in zip(x,y): compare(u,v)
    else: assert math.isclose(x,y,rel_tol=2e-7,abs_tol=2e-10)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    opt=cli.parse_args()
    data=compute()
    if opt.check:
        compare(data,json.loads(HERE.read_text(encoding="utf-8")))
        print("3441 independent BPS finite-ray boundary problem verified")
    else:
        HERE.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
