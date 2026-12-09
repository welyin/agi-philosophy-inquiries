"""Physical displacement and the visibility of the acoustic pole."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent


def uniform_sea(size):
    data = json.loads((BASE/"../../archive_3387_3421/3417/results.json").read_text(encoding="utf-8"))[-1]["root"]
    k = np.pi*((np.arange(size)+.5)/size-.5)
    c, s = math.cos(data["angle"]), math.sin(data["angle"])
    f2 = (2*(c*np.sin(k)-s*np.sin(3*k)))**2
    vel2 = (2*(c*np.cos(k)-3*s*np.cos(3*k)))**2
    z2 = f2[None,None,:]
    base = [m*m+f2[:,None,None]+f2[None,:,None]+z2 for m in data["masses"]]
    g = 1.01/sum(np.mean(w**-.5) for w in base)

    def energy(strain):
        bands = [w+np.expm1(-2*strain)*z2 for w in base]
        lo,hi = 0.,3.
        for _ in range(53):
            x = (lo+hi)/2
            if sum(np.mean((w+x)**-.5) for w in bands)>1/g:
                lo=x
            else:
                hi=x
        return x/g-2*sum(np.mean(np.sqrt(w+x)) for w in bands), x

    h=.0006
    origin,x=energy(0)
    p1,m1,p2,m2 = [energy(y)[0] for y in (h,-h,2*h,-2*h)]
    pressure=(8*(p1-m1)-(p2-m2))/(12*h)
    modulus=12+(16*(p1+m1)-p2-m2-30*origin)/(12*h*h)
    gradient=sum(np.mean(vel2[None,None,:]*(1-z2/(w+x))/np.sqrt(w+x)/2) for w in base)
    return {"sea_pressure":pressure, "total_modulus":modulus, "clock_gradient":gradient,
            "left_clock_effective_gradient":gradient-pressure**2/(4*modulus),
            "left_clock_imag_strain_per_ihatqN":-pressure/(2*modulus)}


def finite_mode(row,pressure):
    q=row["q"]
    d=2*math.sin(q/2)
    a=row["gap_relaxed_rate_kernel_per_q2"]*q*q
    b=row["mixed_rate_strain_per_q2"]*q*q
    c=row["rod_modulus"]
    h=np.array([[a,b*d],[b*d,c*d*d]])
    vals,v=np.linalg.eigh(h)
    freq=np.sqrt(vals)
    weights=v[0]**2
    ratios=d*v[1]/v[0]
    delay=7*math.pi/freq[0]
    width=.2/freq[1]
    filter_fast=abs(2*math.cos(freq[1]*delay/2))*np.sinc(freq[1]*width/(2*math.pi))
    clock_peak=filter_fast*weights[1]/freq[1]
    strain_peak=clock_peak*abs(ratios[1])
    static_acoustic_fraction=(weights[1]/vals[1])/sum(weights/vals)
    assert abs(sum(weights/vals)-1/(a-b*b/c))<1e-8
    # Moving the preload energy clock from bond midpoint average to the left site.
    bleft=b+1j*pressure*math.sin(q/2)
    # Voltage supplied to the rod by a separate, fixed clock instead.
    bseparate=b+pressure*math.cos(q/2)
    assert a*c-abs(bleft)**2>0 and a*c-bseparate*bseparate<0
    return {"wavelength":row["length"],"frequency_clock_sound":freq.tolist(),
            "static_strain_per_pure_clock":-b/c,"mode_strain_over_clock":ratios.tolist(),
            "clock_oscillator_weights":weights.tolist(),"sound_share_static_clock_susceptibility":static_acoustic_fraction,
            "pulse_delay":delay,"pulse_width":width,"clock_peak_per_impulse":clock_peak,
            "strain_peak_per_impulse":strain_peak,"absorbed_energy_per_impulse_squared":filter_fast**2*weights[1]/2,
            "relative_delay_error_for_tenth_clock_leak":.1*clock_peak/(weights[0]*delay),
            "left_clock_imag_strain_for_imposed_clock":-bleft.imag/c,
            "left_clock_released_gradient":(a-abs(bleft)**2/c)/d**2,
            "separately_clocked_rod_determinant":a*c-bseparate*bseparate}


def compute():
    coarse=uniform_sea(32)
    fine=uniform_sea(48)
    assert all(abs(coarse[k]-fine[k])<3e-7 for k in coarse)
    tables=json.loads((BASE/"results.json").read_text(encoding="utf-8"))["uniform_and_periodic_response"]
    exact=max(tables,key=lambda t:t["mesh"])
    assert abs(fine["sea_pressure"]-exact["uniform"]["sea_first_derivative"])<5e-8
    assert abs(fine["total_modulus"]-exact["uniform"]["total_relaxed_modulus"])<5e-7
    rows=[finite_mode(row,fine["sea_pressure"]) for row in exact["modes"]]
    return {"uniform":fine,"finite_acoustic_and_support_tests":rows}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=2e-7)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    data=compute()
    dst=BASE/"independent_results.json"
    if args.check:
        assert close(data,json.loads(dst.read_text(encoding="utf-8")))
        print("3448 independent OK: displacement poles, two-pulse filter, relocated preload clock")
    else:
        dst.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
