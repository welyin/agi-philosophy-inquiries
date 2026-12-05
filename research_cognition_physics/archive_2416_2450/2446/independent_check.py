"""Two incident reference temperatures and two sides of one closed reflecting boundary."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def profile(u, sign):
    angle=2*np.pi*u
    s,c=np.sin(angle),np.cos(angle)
    d=1+sign*s**3/2
    first=sign*3*np.pi*s**2*c
    second=sign*6*np.pi**2*(2*s*c**2-s**3)
    ray=u+sign*(3*(1-c)-(1-np.cos(3*angle))/3)/(16*np.pi)
    a=-(second/d-1.5*(first/d)**2)/(24*np.pi)
    return ray,d,first,a


def rounded(x):
    return round(float(x),10)+0.


def analytic_work(power,terms=18):
    # Integral of sin^(4+6j) cos^2 and the positive even binomial series.
    pref=3*np.pi/16
    total=0.
    for j in range(terms):
        n=2+3*j
        moment=math.comb(2*n,n)/(4**n*(2*n+2))
        total+=math.comb(2*j+power-1,power-1)*moment/4**j
    first=math.comb(2*terms+power-1,power-1)/4**terms
    ratio=math.comb(2*terms+2+power-1,power-1)/math.comb(2*terms+power-1,power-1)/4
    return pref*total,pref*first/(1-ratio)


def compute():
    budget=3/(64*np.log(2))
    results=[]
    for sign in (1,-1):
        sample=(np.arange(32768)+.5)/32768
        _,d,dp,anomaly=profile(sample,sign)
        left_anomaly=-anomaly/d**2
        er=np.mean(anomaly)
        el=np.mean(left_anomaly*d)
        right,bound_r=analytic_work(2)
        left,bound_l=analytic_work(3)
        assert abs(er-right)<bound_r+1.e-13 and abs(el-left)<bound_l+1.e-13
        assert er < budget < er+el
        assert right+bound_r<budget<2*(3*np.pi/256)
        lo,hi=.125,.375
        u=lo+(hi-lo)*(np.arange(32768)+.5)/32768
        v,der,_,an=profile(u,sign)
        ends,de,_,_=profile(np.array([lo,hi]),sign)
        means=[]
        ent=[]
        for beta in (4.,2.,1.):
            incident=np.pi/(12*beta**2)
            means.append(np.mean(der**2*incident+an))
            factor=beta*np.sinh(np.pi*(ends[1]-ends[0])/beta)/(np.pi*(hi-lo)*np.sqrt(de.prod()))
            ent.append(np.log(factor)/6)
        delta=np.pi/12*(1/2**2-1/4**2)
        m2=(means[1]-means[0])/delta
        m1=np.diff(ends)[0]/(hi-lo)
        recovered_anomaly=means[0]-np.pi/(12*4**2)*m2
        assert abs(recovered_anomaly-np.mean(an))<1.e-12
        predicted_third=recovered_anomaly+np.pi/12*m2
        assert abs(means[2]-predicted_third)<1.e-11
        assert m2-m1**2>0 and np.isclose(m2-m1**2,np.var(der),atol=1.e-9)
        results.append(dict(sign=sign, window=[lo,hi], doppler_mean=rounded(m1),
                            doppler_variance_from_flux_and_clocks=rounded(m2-m1**2),
                            outgoing_window_fluxes=[rounded(v) for v in means],
                            recovered_mean_vacuum_flux=rounded(recovered_anomaly),
                            thermal_window_entropy_minus_static_vacuum=[rounded(v) for v in ent],
                            right_vacuum_energy=rounded(er),left_vacuum_energy=rounded(el),
                            two_side_vacuum_cost=rounded(er+el),
                            left_thermal_work_per_incident_flux=rounded(np.mean(1/d-1))))
    return dict(round=2446,units="hbar=kB=wave speed=L=gap=central charge=1",capture_budget=rounded(budget),
                rigorous_two_side_lower=rounded(6*np.pi/256),right_energy_series_tail_bound=bound_r,
                left_energy_series_tail_bound=bound_l,profiles=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(compute(),indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()
    out=Path(__file__).with_name("independent_results.json")
    if args.check or out.exists():
        assert out.read_bytes()==raw
    else:
        with out.open("xb") as stream:
            stream.write(raw)
    print("2446 independent",hashlib.sha256(raw).hexdigest()[:12])

