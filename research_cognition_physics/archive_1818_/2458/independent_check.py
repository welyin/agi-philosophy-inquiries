"""Finite-band lens response from source-to-screen and inter-band angular rulers."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def segment(q,h):
    if q==0:
        return np.array([[1.,h],[0.,1.]])
    scale=math.sqrt(abs(q))
    cos,sin=(math.cos,math.sin) if q>0 else (math.cosh,math.sinh)
    s=sin(scale*h)/scale
    return np.array([[cos(scale*h),s],[-q*s,cos(scale*h)]])


def distance(profile,i,j):
    state=np.array([0.,1.])
    for q in profile[i:j]:
        state=segment(q,1/len(profile))@state
    return state[0]


def ratio(profile,i,j):
    end=len(profile)
    return (distance(profile,0,end)*distance(profile,i,j)/
            (distance(profile,i,end)*distance(profile,0,j)))


def evaluate(base,band_a,band_b):
    end=len(base)
    a=np.flatnonzero(band_a)
    b=np.flatnonzero(band_b)
    lo=ratio(base,a[-1]+1,b[0])
    hi=ratio(base,a[0],b[-1]+1)
    d0=distance(base,0,end)
    da=distance(base+band_a,0,end)/d0
    db=distance(base+band_b,0,end)/d0
    dab=distance(base+band_a+band_b,0,end)/d0
    measured=(dab-da-db+1)/((1-da)*(1-db))
    assert 0<lo<=measured+1e-10 and measured<=hi+1e-10 and hi<1
    return da,db,dab,measured,lo,hi


def response(da,db,r):
    return da+db-1+r*(1-da)*(1-db)


def affine_clock(chi,amplitude):
    return chi+amplitude*(math.sin(2*math.pi*chi)/(4*math.pi)-
                          math.sin(10*math.pi*chi)/(40*math.pi)-
                          math.sin(6*math.pi*chi)/(24*math.pi))


def sig(x):
    return float(format(float(x),".12g"))


def compute():
    size=128
    a=np.zeros(size)
    b=np.zeros(size)
    a[28:36]=b[92:100]=.4/(1/16)
    base=np.zeros(size)
    da,db,dab,measured,lo,hi=evaluate(base,a,b)
    assert abs(lo-448/529)<2e-14 and abs(hi-576/625)<2e-14
    exact=[response(da,db,lo),response(da,db,hi)]
    assert exact[0]<dab<exact[1]
    eps=.002
    delta=.0002
    lower=lo*((1-eps)/(1+eps))**2
    upper=min(1.,hi*((1+eps)/(1-eps))**2)
    rough=[response(da-delta,db-delta,lower),response(da+delta,db+delta,upper)]
    coincident=distance(2*a,0,size)
    assert rough[0] > coincident+delta

    rng=np.random.default_rng(2458)
    min_slack=1.
    for draw in range(12):
        q=.2*np.cos(2*np.pi*np.arange(size)/size)+.03*rng.uniform(-1,1,size)
        av=a*rng.uniform(.1,2.,size)
        bv=b*rng.uniform(.1,2.,size)
        _,_,_,r,l,h=evaluate(q,av,bv)
        min_slack=min(min_slack,r-l,h-r)
    # A common scale per emitter and an independent one per screen cancel.
    emit=np.array([.81,1.31])
    rec=np.array([1.77,.67])
    ruler=np.array([[.75,1.],[.5,.75]])*emit[:,None]*rec[None,:]
    assert abs(ruler[0,1]*ruler[1,0]/(ruler[1,1]*ruler[0,0])-8/9)<2e-14

    clocks=[]
    for g in [0.,.8]:
        t=affine_clock(.25,g)
        s=affine_clock(.75,g)
        u=(s-t)/((1-t)*s)
        for point in [0.,.25,.75,1.]:
            rate=1+g*math.cos(2*math.pi*point)*math.sin(4*math.pi*point)**2
            assert abs(rate-1)<1e-14
        # Both single pulses have the same calibrated point-source radius loss.
        qa=.075/(t*(1-t))
        qb=.075/(s*(1-s))
        f=lambda d: segment(0,d)
        js=lambda k: np.array([[1.,0.],[-k,1.]])
        double=(f(1-s)@js(qb)@f(s-t)@js(qa)@f(t))[0,1]
        assert abs(double-response(.925,.925,u))<1e-15
        clocks.append({"longitudinal_lapse_amplitude":g,"affine_centers":[sig(t),sig(s)],
                       "single_gains_recalibrated":[sig(qa),sig(qb)],
                       "empty_angular_ratio":sig(u),"two_pulse_radius":sig(double)})
    return {"round":2458,"independent":True,"kL":.4,"full_width_over_L":.0625,
            "single_radii_over_empty":[sig(da),sig(db)],"finite_two_band_radius_over_empty":sig(dab),
            "fitted_optical_cross_ratio":sig(measured),"edge_cross_ratio_range":list(map(sig,[lo,hi])),
            "predicted_radius_range_from_single_pulses_and_edge_rulers":list(map(sig,exact)),
            "predicted_area_range_over_empty":list(map(sig,np.square(exact))),
            "imperfect_rulers_and_single_read_radius_range":list(map(sig,rough)),
            "coincident_uniform_radius_control":sig(coincident),
            "nonuniform_signed_background_positive_added_lens_min_slack":sig(min_slack),
            "identical_marker_radar_and_single_pulse_examples":clocks}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    raw=(json.dumps(compute(),indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()
    dest=HERE/"independent_results.json"
    if args.check or dest.exists():
        assert dest.read_bytes()==raw
    else:
        with dest.open("xb") as out:
            out.write(raw)
    print("2458 independent",hashlib.sha256(raw).hexdigest()[:12])
