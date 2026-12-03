"""Check paid outgoing flux against two ingoing frequency probes and their actual arrival times."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"1859"
WIDTH = 0.12
FREQUENCY_LOG_ERROR = 1.e-7


def near(x,y,tol=3.e-12):
    np.testing.assert_allclose(x,y,atol=tol,rtol=0)


def star(r,m):
    return r+2*m*math.log(r/(2*m)-1)


def gain(r,high,low):
    return math.log1p(2*(high-low)/(r-2*high))


def trace_ray(emitted, start, high, low, r1, r2, steps=64, profile=0):
    # Both pulses enter at R2 in the same stationary initial geometry.
    target = star(r2,high)-(start-emitted)/2
    a,b = r1,r2
    assert star(a,high)<target<star(b,high)
    for _ in range(64):
        mid=(a+b)/2
        if star(mid,high)<target:
            a=mid
        else:
            b=mid
    initial=(a+b)/2
    def derivatives(t,z):
        s=t/WIDTH
        if profile == 0:
            fraction=s*s*(3-2*s)
            slope=6*s*(1-s)
        else:
            fraction=s**3*(10-15*s+6*s*s)
            slope=30*s*s*(1-s)**2
        m = high-(high-low)*fraction
        mdot = -(high-low)*slope/WIDTH
        r=z[0]
        return np.array([-(1-2*m/r)/2, -2*mdot/(r-2*m)])
    z=np.array([initial,0.])
    dt=WIDTH/steps
    for i in range(steps):
        t=i*dt
        k1=derivatives(t,z)
        k2=derivatives(t+dt/2,z+k1*dt/2)
        k3=derivatives(t+dt/2,z+k2*dt/2)
        k4=derivatives(t+dt,z+k3*dt)
        z+=dt*(k1+2*k2+2*k3+k4)/6
    arrived=start+WIDTH+2*(star(z[0],low)-star(r1,low))
    assert start+WIDTH < arrived
    return initial,z[0],z[1],arrived


def inverse_mass(logratio, near_radius, far_radius, low):
    a=near_radius-2*low
    b=far_radius-2*low
    excess=math.expm1(logratio)
    return excess*a*b/(2*((b-a)+b*excess))


def clean(v):
    if isinstance(v,dict):
        return {k:clean(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):
        return [clean(x) for x in v]
    return round(float(v),13) or 0.


def main():
    old=json.loads((OLD/"results.json").read_bytes())
    cfg=json.loads((OLD/"inputs.json").read_bytes())
    r1,r2=[cfg["radii"][k] for k in ("inner","outer")]
    source=old["source"]["single_X_energy"]*cfg["new_static_fixture"]["geometry_length_per_KG_energy"]
    mu=cfg["new_static_fixture"]["inner_proper_mass_length_base"]
    low=mu-mu**2/(2*r1)
    high=(mu+source)-(mu+source)**2/(2*r1)
    difference=high-low
    def localsum(r):
        return 2*difference/(math.sqrt(1-2*high/r)+math.sqrt(1-2*low/r))
    near(localsum(r1),source)
    near(localsum(r2),old["active_branch"]["outer_proper_mass_gain"])
    ages=[-2*(star(r2,high)-star(r,high)) for r in (15.03,25.03)]
    # Conservative intersection windows independently surveyed, in area radius.
    windows=[[(14.95,15.05),(24.95,25.05)],[(12.,12.12),(22.,22.12)]]
    rows=[]
    ranges=[]
    for i,start in enumerate((0.,6.)):
        window=windows[i]
        ratio_range=[gain(window[0][1],high,low)-gain(window[1][0],high,low),
                     gain(window[0][0],high,low)-gain(window[1][1],high,low)]
        prof=[]
        for profile in (0,1):
            rays=[]
            measured=[]
            for j,emit in enumerate(ages):
                a,b,g,t=trace_ray(emit,start,high,low,r1,r2,profile=profile)
                assert window[j][0]<b<a<window[j][1]
                near(g,trace_ray(emit,start,high,low,r1,r2,steps=128,profile=profile)[2])
                # Independent validation from physical pulse separation at R1,
                # solving the null travel time without using any frequency derivative.
                h=.003
                tplus=trace_ray(emit+h,start,high,low,r1,r2,profile=profile)[3]
                tminus=trace_ray(emit-h,start,high,low,r1,r2,profile=profile)[3]
                jacobian_gain=-math.log((tplus-tminus)/(2*h))
                near(g,jacobian_gain,7e-10)
                measured.append(jacobian_gain)
                rays.append({"radius_at_leading_edge":a,"radius_at_trailing_edge":b,
                             "log_frequency_gain":g,"arrival_u":t})
            s=rays[0]["log_frequency_gain"]-rays[1]["log_frequency_gain"]
            assert ratio_range[0] < s < ratio_range[1]
            masswindow=[
                inverse_mass(s-2*FREQUENCY_LOG_ERROR,window[0][0],window[1][1],low),
                inverse_mass(s+2*FREQUENCY_LOG_ERROR,window[0][1],window[1][0],low)]
            assert masswindow[0] < difference < masswindow[1]
            prof.append({"profile":profile,"rays":rays,"log_two_clock_readout":s,
                         "independent_arrival_spacing_log_readout":measured[0]-measured[1],
                         "inverse_mass_difference_interval_given_calibration":masswindow})
        ranges.append(ratio_range)
        rows.append({"begin_u":start,"crossing_radius_windows":window,"log_ratio_interval_any_profile":ratio_range,
                     "examples":prof})
    margin=ranges[1][0]-ranges[0][1]-4*FREQUENCY_LOG_ERROR
    assert margin>0
    return clean({"geometrical_units": {"m_before":high,"m_after":low,"mass_transferred":difference,
                  "inner_calorimetric_energy":localsum(r1),"outer_calorimetric_energy":localsum(r2),
                  "outer_extra_store_change_after_one_full_grid":localsum(r2)-source},
                  "test_emission_u_at_outer_layer":ages,"paid_pulse_retarded_time_width":WIDTH,
                  "per_read_log_frequency_error":FREQUENCY_LOG_ERROR,
                  "max_outgoing_duration_stretch_at_two_clocks":math.sqrt((1-2*high/r2)/(1-2*high/r1)),
                  "min_outgoing_duration_stretch_at_two_clocks":math.sqrt((1-2*low/r2)/(1-2*low/r1)),
                  "cases":rows,"margin_after_both_experimental_windows":margin})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=main()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        if json.loads(path.read_bytes())!=result:
            raise AssertionError("Frozen data differ")
        print("1860 independent PASS",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
