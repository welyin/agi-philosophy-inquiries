"""Finite optical clocks, one-sided flux and the original captured-work budget."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def rounded(x):
    return round(float(x),10)+0.


def quadrature(fun, left=0., right=1., order=80):
    nodes, weights=np.polynomial.legendre.leggauss(order)
    pts=(left+right)/2+(right-left)*nodes/2
    return (right-left)*np.dot(weights,fun(pts))/2


def profile(t, amt):
    # Time variable t = u/L, t in [0,1]. P'(u) is dimensionless.
    s=np.sin(2*np.pi*t)
    c=np.cos(2*np.pi*t)
    b=1+amt*s**3
    bp=amt*6*np.pi*s*s*c
    bpp=amt*3*(2*np.pi)**2*s*(2-3*s*s)
    rp=bp/b
    rpp=bpp/b-rp*rp
    return b,rp,rpp


def time_stamp(t, amt):
    phase=2*np.pi*t
    integ=(2/3-np.cos(phase)+np.cos(phase)**3/3)/(2*np.pi)
    return t+amt*integ


def clock_certificate(t, ptime, slopes, c, dr=0., dm=0.):
    r=np.log(slopes)
    h=np.diff(t)
    diff=np.diff(r)
    # Integral of the exponential of a linear interpolant divided by segment length.
    m0=np.array([math.exp(a)*math.expm1(v)/v if v else math.exp(a)
                 for a,v in zip(r[:-1],diff)])
    mismatch=np.log(np.diff(ptime)/h/m0)
    first=np.maximum(0,np.abs(diff)-2*dr)**2
    extra=4*np.maximum(0,np.abs(mismatch)-dr-dm)**2
    return c*np.sum(first/h)/(48*np.pi),c*np.sum((first+extra)/h)/(48*np.pi)


def compute():
    inp=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    previous=json.loads((HERE.parent/"2443"/"results.json").read_text(encoding="utf8"))
    energy_meter=json.loads((HERE.parent/"2441"/"independent_results.json").read_text(encoding="utf8"))
    c=inp["center_charge"]
    M=inp["old_boundary_thermal_copies"]
    k=previous["frozen_stiffness"]
    w=6**2/(2*M*k)
    assert abs(w-3/(2*M*math.log(2)))<1e-11
    t=np.array(inp["witness_samples_in_window_units"])
    row=[]
    for sign in (1,-1):
        amt=sign*inp["branch_amplitude"]
        def total_density(t):
            b,rp,rpp=profile(t,amt)
            return c*(rp*rp-2*rpp)/(48*np.pi)
        def positive_form(t):
            return c*profile(t,amt)[1]**2/(48*np.pi)
        total=quadrature(positive_form)
        assert abs(total-quadrature(positive_form,order=120))<1e-12
        assert abs(total-quadrature(total_density,order=120))<1e-12
        partial=quadrature(total_density,*inp["first_energy_window_in_window_units"])
        slopes=profile(t,amt)[0]
        stamps=time_stamp(t,amt)
        assert np.allclose(stamps[[0,-1]],[0,1]) and np.all(slopes>0)
        x,y=clock_certificate(t,stamps,slopes,c)
        _,yc=clock_certificate(t,stamps,slopes,c,inp["clock_log_slope_error"],inp["clock_log_mean_slope_error"])
        assert x<yc<y<total
        assert sign*partial>0
        row.append({"source_heat_sign":sign,"timestamps_divided_by_L":[rounded(v) for v in stamps],
                    "clock_slopes":[rounded(v) for v in slopes],
                    "first_quarter_cut_entropy_in_kB":rounded(-c*math.log(slopes[1])/12),
                    "total_right_energy_in_hbar_per_L":rounded(total),
                    "first_window_right_energy_in_hbar_per_L":rounded(partial),
                    "slope_only_bound":rounded(x),"timestamp_and_slope_bound":rounded(y),
                    "timestamp_and_slope_bound_with_clock_errors":rounded(yc)})
    assert row[0]["total_right_energy_in_hbar_per_L"]==row[1]["total_right_energy_in_hbar_per_L"]
    old=[]
    a=np.array(energy_meter["effect_identity"])
    b=np.array(energy_meter["effect_axis"])
    for root in (1,-1):
        counts=a+root*b
        old.append({"old_axis":root,"all_prepared_negative_zero_positive":[rounded(v) for v in counts],
                    "mean_mechanical_capture_in_gap":rounded(w*(counts[0]+counts[2]))})
    windows=[]
    for ell in inp["comparison_durations_hbar_per_gap"]:
        windows.append({"duration":ell,"slope_only_required_in_gap":rounded(row[0]["slope_only_bound"]/ell),
                        "timestamp_required_with_errors_in_gap":rounded(row[0]["timestamp_and_slope_bound_with_clock_errors"]/ell),
                        "specified_path_right_energy_in_gap":rounded(row[0]["total_right_energy_in_hbar_per_L"]/ell)})
    assert windows[0]["slope_only_required_in_gap"]<w<windows[0]["timestamp_required_with_errors_in_gap"]
    assert windows[1]["specified_path_right_energy_in_gap"]<w
    return {"round":2446,"maximum_conditional_transferable_capture_in_gap":rounded(w),
            "field_branches":row,"old_all_start_ledger":old,"duration_comparison":windows}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args=ap.parse_args()
    out=HERE/"results.json"
    data=(json.dumps(compute(),ensure_ascii=False,indent=2)+"\n").encode()
    if args.check or out.exists():
        assert out.read_bytes()==data
    else:
        out.write_bytes(data)
    print("2446 main",hashlib.sha256(data).hexdigest()[:12])
