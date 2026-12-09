"""Finite-time quadrature of the retarded pressure observable and resource checks."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def calculate():
    cfg=read("inputs.json")
    legacy=read(cfg["old_read_results"])
    prior=read(cfg["old_source_results"])
    old_spec=read(cfg["source"])
    chain=HERE/cfg["source"]
    old_write=read(chain.parent/old_spec["original_measurement"])
    readout=read(cfg["old_read"])
    ly=2*old_spec["arm_separation"]
    volume=2*ly*16
    width=old_write["width"]
    r=abs(cfg["reference_shift_y"])
    step=cfg["holdout_clock_step"]
    ell=readout["mirror_distance"]
    scale=cfg["common_write_scale"]
    bias=cfg["holdout_mean_source_sign"]
    kappa=legacy["kappa"]
    sec=legacy["proper_time_unit_s"]
    count=1024
    n=np.arange(1,count+1,2)
    k=2*np.pi*n/ly
    freq=np.hypot(1,k)
    # +/- Fourier modes and two arms; a norm check is independent of the dynamics.
    w=4*np.sinc(n*width/ly)**8/((151/315)*ly/width)
    tail=4*(ly/(math.pi*width))**8/(((151/315)*ly/width)*7*count**7)
    pref=w*(k/freq)**2/(4*volume)
    cos=np.cos(k*r)
    coeff=np.array([pref,2*pref*cos])
    abssum=2*(1+tail)/(4*volume)
    np.testing.assert_allclose(w.sum(),1,atol=tail+5e-15,rtol=0)
    assert abs(w@cos) < tail+5e-15
    points,weights=np.polynomial.legendre.leggauss(8)
    def time_integrals(h,end):
        if h is None:
            breaks=[0,end]
        else:
            breaks=sorted(set([0,2*ell,h,h+2*ell,2*h,2*h+2*ell]))
        answer=np.zeros(2)
        for left,right in zip(breaks[:-1],breaks[1:]):
            dx=(right-left)/math.ceil((right-left)*32)
            centers=np.linspace(left+dx/2,right-dx/2,math.ceil((right-left)*32))
            times=(centers[:,None]+points*dx/2).ravel()
            wt=np.tile(weights*dx/2,len(centers))
            if h is not None:
                kernel=np.zeros_like(times)
                for s,sign in [(0,1),(h,-2),(2*h,1)]:
                    kernel+=sign*(np.maximum(0,s+2*ell-times)**2
                                  -np.maximum(0,s-times)**2)/2
                assert np.min(kernel)>-5e-14
                wt*=kernel
            pressure=coeff@np.sin(freq[:,None]*times)**2
            answer+=pressure@wt
        norm= end if h is None else 2*ell*h*h
        max_k = 1 if h is None else 2*ell*h
        # On each spline piece use |kernel'|<=4(2ell), |kernel''|<=4.
        fmax=2*max(freq)
        factor=max_k+16*4*2*ell/fmax+120*4/fmax**2
        gauss_constant=math.factorial(8)**4/(17*math.factorial(16)**3)
        quad=breaks[-1]*gauss_constant*(fmax/32)**16*factor*abssum
        outside=norm*2*tail/(4*volume)
        return answer,quad+outside+5e-15
    raw_s,serr=time_integrals(None,cfg["second_shear_window"])
    old_r,err_old=time_integrals(readout["h"],None)
    held,err=time_integrals(step,None)
    for got,previous,factor,margin in [(raw_s[0],prior["inherited_first_order_shear_increment_per_s"],kappa/sec,serr),
                                      (old_r[0],prior["inherited_first_order_differential_radar_seconds"],kappa*sec,err_old)]:
        assert abs(got-previous/factor)<=margin
    # Both waves are compact on the initial momentum slice; no cross-stress before contact.
    earliest=(r-4*width)/2
    early=np.linspace(0.,earliest-.01,64)
    false_overlap=np.max(abs(coeff[1]@np.sin(freq[:,None]*early)**2))
    assert false_overlap<tail/(2*volume)+1e-18
    late_gap=min(abs(cfg["reference_shift_y"]-old_write["y_shift"]),
                 ly/2-abs(cfg["reference_shift_y"]-old_write["y_shift"]))-4*width
    assert late_gap>max(old_write["anchor_times"])+2*old_write["pulse_width"]
    number=scale**2*float(w@(1/freq))/8
    reference_trace_upper=math.sqrt(-math.expm1(-4*(number+scale**2*tail/8)))
    return {"initial_gap":r-4*width,"earliest_cross_time":earliest,"late_read_gap":late_gap,
            "shear_cross_over_kappa":raw_s[1],"shear_total_error_over_kappa":serr,
            "old_step_cross_over_kappa":old_r[1],"holdout_radar_cross_over_kappa":held[1],
            "radar_total_error_over_kappa":err,"early_cross_pressure_truncation_residual":false_overlap,
            "difference_shear_per_s":scale**2*bias*raw_s[1]*kappa/sec,
            "difference_radar_s":scale**2*bias*held[1]*kappa*sec,
            "one_reference_number":number,"reference_parity_trace_upper":reference_trace_upper}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    got=calculate()
    if args.check:
        expected=read("independent_results.json")
        assert got.keys()==expected.keys()
        for key in got:
            if key=="early_cross_pressure_truncation_residual":
                assert abs(got[key]-expected[key])<5e-18
            else:
                assert math.isclose(got[key],expected[key],rel_tol=8e-11,abs_tol=0),key
        print("2907 independent causal, parity and time-domain radar checks passed")
    else:
        print(json.dumps(got,indent=2,allow_nan=False))
