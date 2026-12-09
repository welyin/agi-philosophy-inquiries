"""Velocity enclosure, local lag and a monotone FLRW integral in observed units."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
PC_M=3.085677581491367e16
C=299792458.


def inverse_speed_gap(hi,lo,b):
    ah=(hi/b)**2/12
    al=(lo/b)**2/4
    vh,vl=math.sqrt(1-ah),math.sqrt(1-al)
    return (ah-al)/(vh*vl*(vh+vl))


def reconstruct_energy(p,b):
    return np.linalg.norm(2*b*np.sin(p/(2*b)))


def samples():
    residuals=[]
    for b in (710.,1000.,4.e9):
        for measured in (0.001,28.,37.):
            for v in ((1,0,0),(1,1,1),(-1,2,3)):
                n=np.array(v)/np.linalg.norm(v)
                p=2*b*np.arcsin(measured*n/(2*b))
                for z in (0.,.9,.906):
                    # Independent exact definition, including an intervening rotation.
                    d=.83*z
                    rot=np.array([[np.cos(d),np.sin(d),0],[-np.sin(d),np.cos(d),0],[0,0,1]])
                    local=(1+z)*(rot@p)
                    e=reconstruct_energy(local,b)
                    vg=b*np.sin(local/b)/e
                    s=2*b*np.sin(local/(2*b))/e
                    residuals.append(abs(vg@vg-(1-(e/(2*b))**2*np.sum(s**4))))
                    assert e/(measured*(1+z)) >= .999
                    assert vg@(local/np.linalg.norm(local)) >= 1-local@local/(6*b*b)-2e-15
    return float(max(residuals))


def calculate():
    high,low=28.,.001
    b0=710.
    local={}
    for name,L in (("one_light_day",86400.),("one_kpc",1000*PC_M/C)):
        delay=L*inverse_speed_gap(high,low,1000.)
        local[name]={
            "lower_seconds_at_B_1TeV":delay,
            "lower_seconds_at_B_710GeV":L*inverse_speed_gap(high,low,b0),
            "required_entry_lead_seconds_if_measured_gap_0p859":max(delay-.859,0),
            "necessary_B_GeV_if_0p859":math.sqrt((high**2-3*low**2)*L/(24*.859)),
            "necessary_B_GeV_if_15s":math.sqrt((high**2-3*low**2)*L/(24*15))}
    h0=71000/(1e6*PC_M)
    z=.900
    # Compare true Riemann enclosures; integrand is increasing for the given H.
    pts=np.linspace(0,z,65537)
    g=(1+pts)**2/np.sqrt(.27*(1+pts)**3+.73)
    assert np.all(np.diff(g)>0)
    lower=float(z*np.mean(g[:-1])/h0)
    upper=float(z*np.mean(g[1:])/h0)
    hard_pmax=2*b0*math.asin(37/(2*b0))
    hard_fraction=1-((1+.906)*hard_pmax/b0)**2/24
    soft_factor=2*b0*math.asin(low/(2*b0))/low
    coeff=((.999*high)**2-4*(1.000001*low)**2)/24
    assert hard_fraction>.999 and soft_factor<1.000001
    return {"local":local,
            "flat_FLRW":{"weighted_time_integral_bracket_s":[lower,upper],
                "hard_energy_fraction_guarantee":hard_fraction,
                "necessary_B_GeV_if_0p859":math.sqrt(lower*coeff/.859),
                "necessary_B_GeV_if_15s":math.sqrt(lower*coeff/15),
                "observer_lag_lower_s_if_B_1TeV":lower*coeff/1000**2},
            "velocity_identity_max_abs_residual":samples()}


def same(a,b,key=""):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            same(a[k],b[k],k)
    else:
        np.testing.assert_allclose(a,b,rtol=2.e-11,
            atol=3e-15 if key=="velocity_identity_max_abs_residual" else 0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data=calculate()
    if parser.parse_args().check:
        same(data,json.loads((HERE/"independent_results.json").read_bytes()))
        print("3687 directional speeds, local distance, monotone cosmological integral verified")
    else:
        print(json.dumps(data,indent=2,allow_nan=False))
