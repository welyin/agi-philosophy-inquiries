"""Exact rational lower bound, with independent quadrature of the shifted packet kernel."""
import argparse
from fractions import Fraction as F
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def beta_integral(power):
    answer = F(2)
    for i in range(1,power+1):
        answer *= F(2*i,2*i+1)
    return answer


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def calculate():
    cfg=read(HERE/"inputs.json")
    runs=read(HERE/cfg["previous_run"])
    thermal=read(HERE/cfg["thermometer"])
    beta=-math.log(thermal["low_reference_ratio"])/thermal["low_gap"]
    rates=[2*math.pi*f/beta for f in runs["acceleration_factors"]]
    unit_scale=read(HERE/cfg["units_fixture"])["new_invariant_speed"]
    assert unit_scale==4
    old_rates=[k/unit_scale for k in rates]
    assert min(rates)>12 and max(rates)<28 and max(runs["gaps"])==3.2
    # Exact normalisation integral of the compact C^9 packet.
    power=cfg["packet_power"]
    ratio=beta_integral(power)**2/beta_integral(2*power)
    assert power==10 and cfg["transverse_halfwidth"]==.25
    lower1=F(2,7)*F(3,10)**4*F(1,10)**2*F(1,4)**2*F(1,28)*ratio**3
    core=F(3,280)*lower1**2
    tent=F(23,24)**4
    inner=2*math.cos(.25)*math.exp(-(7/4)*(5/12)*math.cosh(1))
    tails=40*math.exp(-3-math.exp(6)/20)
    assert inner-tails > .5 and math.exp(-math.pi/8)>.6
    assert all(3/(4*r)>1/10 and 5/(4*r)<5/12 and 1/(4*r)>1/28 for r in old_rates)
    # Pointwise quadrature is a regression, not the source of the lower bound.
    xs,ws=np.polynomial.legendre.leggauss(64)
    us,wu=np.polynomial.legendre.leggauss(128)
    u=10*us
    kernel_samples=[]
    for rate in old_rates:
        z=(1+xs/4)/rate
        for mt in [1.,math.sqrt(3)]:
            for k in [-.25,0.,.25]:
                # Divide by integral of normalized z profile and ignore known Fourier prefactors.
                weights=ws*(1-xs**2)**power
                transform=np.exp(-mt*z[:,None]*np.cosh(u)[None,:])
                wave=np.exp((.5-1j*k)*u)
                shifted=weights @ (transform @ (10*wu*wave)) / sum(weights)
                assert shifted.real > .5
                kernel_samples.append(float(shifted.real))
    duration=cfg["spectral_ratio_witness_T"]
    radius=cfg["ratio_outer_radius"]
    amplitude=cfg["coupling_for_ideal_ratio"]
    response=float(tent*core*duration)
    ustar=16/(radius**4*duration**2*response)
    ideal_probability=amplitude**2*response
    s=amplitude*duration/2
    remainder=math.exp(s)*s**3/6
    probability_error=2*s*remainder+remainder**2
    op_error=cfg["required_absolute_device_error_per_outcome"]
    rho=(probability_error+op_error)/ideal_probability
    assert rho<1
    log_err=max(2*math.pi/rate for rate in rates)*radius+math.log1p(ustar)+math.log1p(rho)-math.log1p(-rho)
    assert math.expm1(log_err) < runs["relative_ratio_tolerance"]
    return {"packet_I10_squared_over_I20":float(ratio),"rates":rates,"old_rates":old_rates,
            "shifted_inner_lower":inner,"shifted_two_tails_upper":tails,
            "shifted_quadrature_min_regression":min(kernel_samples),"single_density_lower":float(lower1),
            "core_T_mass_lower_exact":str(core),"core_T_mass_lower":float(core),
            "tent_responses":[{"half_time":t,"core_mass_lower":float(core/t),
                              "response_lower":float(tent*core*t)} for t in cfg["comparison_T"]],
            "ideal_ratio_witness":{"T":duration,"response_lower":response,"second_order_probability_lower":ideal_probability,
                                  "higher_order_probability_error_upper":probability_error,
                                  "required_abs_device_error":op_error,"conditional_probability_lower":ideal_probability-probability_error-op_error,
                                  "minimum_single_leg_log_mass_ratios":[2*duration*k for k in rates],
                                  "ratio_relative_error_upper":math.expm1(log_err)}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    data=calculate()
    path=HERE/"results.json"
    if args.write:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    else:
        def equal(x,y):
            if isinstance(x,dict):
                assert x.keys()==y.keys()
                for key in x:
                    equal(x[key],y[key])
            elif isinstance(x,list):
                assert len(x)==len(y)
                for a,b in zip(x,y):
                    equal(a,b)
            elif isinstance(x,str):
                assert x==y
            else:
                assert math.isclose(x,y,rel_tol=1e-11,abs_tol=0)
        equal(data,read(path))
    print(json.dumps(data))
