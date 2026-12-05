"""Finite point-detector response bounds and a two-line, blank-subtracted holdout."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PI = math.pi


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def inertial(x):
    # sin^2(z/2)=(1-cos(z))/2. The total variation of (z-x)/z^6
    # controls the oscillatory remainder after one integration by parts.
    assert x>2*PI
    main=1/(40*x**4)
    error=5**5/(6**6*x**5)
    scale=4*PI**2
    return [scale*(main-error),scale*(main+error)/(1-(2*PI/x)**2)**2]


def planck_weight(u,b):
    vals=np.empty_like(u)
    nonzero=u!=0
    vals[~nonzero]=1/b
    vals[nonzero]=u[nonzero]/np.expm1(b*u[nonzero])
    return vals


def thermal(x,b,cut,count):
    grid=np.linspace(0,cut,count+1)
    width=cut/count
    mid=(grid[1:]+grid[:-1])/2
    w=planck_weight(grid,b)
    lo=np.zeros_like(mid)
    hi=np.zeros_like(mid)
    # |sin(z/2)| Lipschitz and z(z^2-4pi²) monotone on the integration range.
    # A guard exceeds the double-precision phase reduction error for these two x.
    guard=2e-11
    for sign in [-1,1]:
        z=x+sign*mid
        s=np.abs(np.sin(z/2))
        lower=z-width/2-guard
        upper=z+width/2+guard
        assert lower.min()>2*PI
        denom=lambda y:y*(y*y-4*PI**2)
        lo+=(4*PI**2*np.maximum(s-width/4-guard,0)/denom(upper))**2
        hi+=(4*PI**2*np.minimum(s+width/4+guard,1)/denom(lower))**2
    factor=1/(4*PI**2)
    tail=0.5*math.exp(-b*cut)*(cut/b+1/b**2)/(1-math.exp(-b*cut))*factor
    return [float((1-2e-12)*width*factor*(w[1:]*lo).sum()),
            float((1+2e-12)*width*factor*(w[:-1]*hi).sum()+tail)],tail


def calculate():
    conf=read("inputs.json")
    det=read(conf["clock"])
    gap=read(conf["gap"])["gap_KG"]
    p=read(conf["gap"])["p"]
    conv=read(conf["unit_conversion"])["new_static_fixture"]["geometry_length_per_KG_energy"]
    action=read(conf["action"])["action_length_squared"]
    geo=read(conf["geometry"])
    a=geo["boost_normalization"]
    t=det["proper_contact_duration"]
    assert t <= (det["record_deadline_rapidity"]-det["contact_start_rapidity"])/a
    beta=2*PI/a
    b=beta/t
    coupling=conf["weak_coupling_example"]
    rows=[]
    for n in (1,2):
        omega=n*gap*conv/action
        x=t*omega
        zero=inertial(x)
        dif,tail=thermal(x,b,conf["thermal_convolution_dimensionless_cut"],
                         conf["thermal_convolution_bins"])
        assert 0 < dif[0] <= dif[1] < zero[0] and tail < dif[0]*1e-9
        up=[zero[i]+dif[i] for i in range(2)]
        asym=x*3/(16*PI)
        ratio=[v/(v+asym) for v in up]
        mat=[-math.log(ratio[1])/(n*gap),-math.log(ratio[0])/(n*gap)]
        epsilon=conf["binary_error_target"]
        lower_N=2*(1-2*epsilon)**2*(coupling**2*zero[0])*(1-coupling**2*zero[1])/(coupling**2*dif[1])**2
        rows.append({"gap_multiplier":n,"omega_per_L0":omega,"x":x,
                     "unruh_stationary_log_odds":-beta*omega,
                     "inertial_up_coefficient_bounds":zero,"acceleration_excess_bounds":dif,
                     "absolute_tail_bound":tail,"accelerated_up_bounds":up,
                     "down_minus_up_both_arms":asym,"finite_accelerated_odds":ratio,
                     "apparent_beta_per_KG":mat,
                     "accelerated_up_probability_at_example_coupling_leading":[coupling**2*v for v in up],
                     "delta_probability_at_example_coupling_leading":[coupling**2*v for v in dif],
                     "lower_trials_for_5pct_equal_prior_discrimination_using_up_records_leading":lower_N})
    one,two=rows
    phase_max=PI*(2*round((one["x"]/PI-1)/2)+1)
    shifted_duration=phase_max/one["omega_per_L0"]
    alt=[thermal(n*phase_max,beta/shifted_duration,conf["thermal_convolution_dimensionless_cut"],
                 conf["thermal_convolution_bins"])[0] for n in (1,2)]
    start=det["contact_start_rapidity"]
    x0=geo["emitter_position"]
    distance=geo["receiver_separation_from_emitter"]
    margins=[x_i-t_i-math.exp(-start)/a for x_i,t_i in (
        (x0,0),(x0-distance,distance),(x0+distance,distance))]
    assert min(margins)>1.27 and math.cosh(start)/a > x0+distance
    x,y=one["acceleration_excess_bounds"],two["acceleration_excess_bounds"]
    return {"context":{"a_inverse_L0":a,"duration_L0":t,"beta_vacuum_in_KG":beta*conv/action,
                       "material_single_odds":p/(1-p),"coupling_example":coupling},
            "source_to_probe":{"light_cone_clearance_at_start":margins,
                               "min_clearance_for_contact":min(margins)},
            "pulse_duration_sensitivity":{"new_duration":shifted_duration,
                "relative_change":shifted_duration/t-1,"absolute_time_change":shifted_duration-t,
                "second_over_first_excess":[alt[1][0]/alt[0][1],alt[1][1]/alt[0][0]]},
            "response":rows,"holdouts":{
                "second_over_first_acceleration_excess":[y[0]/x[1],y[1]/x[0]],
                "second_excess_over_first_down_up_asymmetry":[v/one["down_minus_up_both_arms"] for v in y],
                "second_over_first_down_up_asymmetry":two["down_minus_up_both_arms"]/one["down_minus_up_both_arms"]}}


def round_tree(x):
    if isinstance(x,dict):
        return {k:round_tree(v) for k,v in x.items()}
    if isinstance(x,list):
        return [round_tree(v) for v in x]
    if isinstance(x,float):
        return float(f"{x:.12g}")
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=round_tree(calculate())
    data=json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    if args.check:
        assert result==read("results.json"), "stored results differ"
    else:
        (HERE/"results.json").write_text(data,encoding="utf-8")
    print("1873 verified",hashlib.sha256(data.encode()).hexdigest()[:12])
