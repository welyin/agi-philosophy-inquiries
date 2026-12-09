"""Graphite transient gratings: local positive exchange, poles, and angular continuum."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def root(fun, lo, hi):
    flo = fun(lo)
    assert flo*fun(hi) < 0
    for _ in range(65):
        mid = (lo+hi)/2
        if flo*fun(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def continuum(period_um, time_ns, dip):
    # Angular average of energy carriers moving at constant speed in the sheet.
    angles = 2*math.pi*np.arange(4096)/4096
    along = np.cos(angles)

    def j0(z):
        return np.mean(np.cos(z*along)).item()

    def minus_derivative(z):
        return np.mean(along*np.sin(z*along)).item()

    z_min = root(minus_derivative,3,4.5)
    z_max = root(minus_derivative,6.5,7.5)
    fraction = dip/-j0(z_min)
    speed = 1e3*z_min*period_um/(2*math.pi*time_ns)
    # A second, separately energy conserving, quickly diffusing sector.
    def signal(t):
        return fraction*j0(z_min*t)+(1-fraction)*math.exp(-20*t)

    def signal_derivative(t):
        return -fraction*z_min*minus_derivative(z_min*t)-20*(1-fraction)*math.exp(-20*t)

    t_negative = root(signal_derivative,.99,1.01)
    t_positive = root(signal_derivative,1.7,1.95)
    assert abs(t_positive-z_max/z_min) < 2e-12
    assert abs(signal(t_negative)+dip) < 3e-9
    return {"branch_cut_speed_m_s":speed,"ballistic_fraction":fraction,
            "first_minimum_ns":t_negative*time_ns,"first_minimum":signal(t_negative),
            "next_maximum_ns":t_positive*time_ns,"next_maximum":signal(t_positive),
            "diffusivity_m2_s":20/(time_ns*1e-9*(2*math.pi/(period_um*1e-6))**2)}


def calc():
    period, time, dip = 7.5, 1.2, .07
    return {"sources":["https://arxiv.org/pdf/1901.09160","https://doi.org/10.1103/PhysRevB.75.153408"],
            "reported_period_um":period,"reported_approx_dip_ns":time,
            "largest_approx_dip_among_traces":dip,
            "nominal_timing_speed_m_s":1e3*period/(2*time),
            "half_period_time_ns":{
                str(speed):1e3*period/(2*speed) for speed in [1480,3200,3650,14700]},
            "underdamped_pole_for_design_dip":{
                "omega_d_rad_per_ns":math.pi/time,"gamma_per_ns":-math.log(dip)/time,
                "next_maximum_ns":2*time,"next_maximum":dip*dip},
            "continuum_for_design_dip":continuum(period,time,dip)}


def rounded(value):
    if isinstance(value,dict):
        return {key:rounded(v) for key,v in value.items()}
    if isinstance(value,list):
        return [rounded(v) for v in value]
    return round(value,10) if isinstance(value,float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = rounded(calc())
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        if result != json.loads(target.read_text(encoding="utf-8")):
            raise SystemExit("3140 independent mismatch")
        print("3140 independent OK")
    else:
        target.write_text(json.dumps(result, indent=2)+"\n",encoding="utf-8")
