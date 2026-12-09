"""Onsite single-pump and edge two-end exchange at fixed pump number."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def orbital(k,angle):
    return (2*(np.cos(angle)*np.sin(k)-np.sin(angle)*np.sin(3*k)),
            2*(np.cos(angle)*np.cos(k)-3*np.sin(angle)*np.cos(3*k)))


def bulk(angle,masses,n):
    x,w=np.polynomial.legendre.leggauss(n)
    x=(x+1)/2
    w=w/2
    radius=x[:,None,None]
    nodes=[radius,np.multiply(radius,x[None,:,None]),np.multiply(radius,x[None,None,:])]
    weights=3*radius**2*w[:,None,None]*w[None,:,None]*w[None,None,:]
    f,v=zip(*(orbital(k*np.pi/2,angle) for k in nodes))
    kin=sum(a*a for a in f)
    def mean(a):
        return float(np.sum(weights*a))
    kappa=0.
    compress=0.
    for m in masses:
        e=np.sqrt(kin+m*m)
        kappa+=mean(sum(vel**2*(1-p*p/e**2) for p,vel in zip(f,v))/(12*e))
        compress+=mean(m**4/(4*e**3))
    def e0(y):
        return -sum(mean(np.sqrt(y*m*m+y*y*kin)) for m in masses)
    h=.002
    sec=(-e0(1+2*h)+16*e0(1+h)-30*e0(1)+16*e0(1-h)-e0(1-2*h))/(12*h*h)
    assert abs(sec-compress)<6e-8
    return kappa,compress,sec


def finite(angle,L,jump,energy,time):
    k=2*np.pi*(np.arange(L)+.5)/L
    a=orbital(k,angle)[0]
    x,y,z=np.ix_(a,a,a)
    e=np.sqrt(x*x+y*y+z*z)
    ep=np.roll(e,-1,axis=2)
    qp=np.roll(a,-1)
    prod=x*x+y*y+z*qp[None,None,:]
    kernel=2*np.mean((e*ep-prod)/(e+ep))
    q=2*np.pi/L
    lap=4*np.sin(q/2)**2
    total=kernel+jump*lap/2
    # A weak energy pattern consisting of stationary gap excitations with delta rest energy
    # energy*cos(qz). The y source is half the energy. Compare internal frequency sqrt(y).
    dy=-energy/(2*total)
    return dict(length=L,q=q,sea_kernel=kernel,total_kernel=total,kernel_over_q2=total/q**2,
                source_rest_energy_amplitude=energy,
                delta_y_linear=dy,delta_rabi_clock_phase=dy*time/2)


def finite_pump(total,p,elapsed):
    # A genuine fixed-number two-mode state. Matter carries the compensating Rabi charge.
    n=np.arange(total+1)
    logw=np.array([math.lgamma(total+1)-math.lgamma(j+1)-math.lgamma(total-j+1)
                   +j*math.log(p)+(total-j)*math.log1p(-p) for j in n])
    weights=np.exp(logw-logw.max())
    weights/=sum(weights)
    n0=total/2
    hop=np.sqrt(n*(total-n+1))/n0
    rabi=np.sqrt(n/n0)
    ph=float(weights@np.sin(hop*elapsed)**2)
    pr=float(weights@np.sin(rabi*elapsed)**2)
    at_source=n-1
    nmean=float(weights@(n*np.cos(hop*elapsed)**2+at_source*np.sin(hop*elapsed)**2))
    assert abs(nmean-(total*p-ph))<2e-10
    return dict(total_pump=total,elapsed=elapsed,binomial_p=p,
                arrival_probability=ph,onsite_excitation=pr,mean_pump_left_after_hop=nmean,
                classical_arrival=math.sin(2*math.sqrt(p*(1-p))*elapsed)**2,
                classical_onsite=math.sin(math.sqrt(2*p)*elapsed)**2)


def run(cfg):
    mat=json.loads((HERE/cfg["material"]).read_text(encoding="utf8"))[-1]["root"]
    angle=mat["angle"]
    result=[]
    for n in cfg["nodes"]:
        km,cm,_=bulk(angle,[0.,0.],n)
        _,cmass,fd=bulk(angle,mat["masses"],n)
        result.append(dict(order=n,massless_sea_gradient=km,massless_bulk_second=cm,
                           filled_two_mass_bulk_second=cmass,finite_difference=fd))
    for k in ("massless_sea_gradient","filled_two_mass_bulk_second"):
        assert abs(result[0][k]-result[-1][k])<4e-9
    coef=result[-1]["massless_sea_gradient"]+cfg["pump_hopping_times_n0"]/2
    boxes=[finite(angle,L,cfg["pump_hopping_times_n0"],cfg["source_energy"],cfg["clock_time"]) for L in cfg["boxes"]]
    assert abs(boxes[-1]["kernel_over_q2"]/coef-1)<.006
    return dict(integration=result,pump_gradient=cfg["pump_hopping_times_n0"]/2,
                total_massless_gradient=coef,finite_periodic_boxes=boxes,
                finite_pump=[finite_pump(m,.35,.9) for m in (16,64,256,1024)])


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)):
        return math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-8)
    return a==b


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    check=ap.parse_args().check
    data=run(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    p=HERE/"results.json"
    if check:
        assert matches(data,json.loads(p.read_text(encoding="utf8")))
    else:
        p.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print(json.dumps(data))
