"""Thermal tomography coverage and death-process phases during a finite contact."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def fourth_order_characteristic(x, a):
    # For j initial photons the loss process drops from j to j-1 at j/T1.
    # Expand its integrated-phase characteristic function in its exact exponents.
    count=56
    diag=np.array([-j*a-1j*math.pi*math.comb(j,4) for j in range(count)])
    coeff=np.zeros(count,complex)
    coeff[0]=1
    chars=np.ones(count,complex)
    for j in range(4,count):
        coeff[:j]*=j*a/(diag[:j]-diag[j])
        coeff[j]=1-coeff[:j].sum()
        chars[j]=coeff[:j+1]@np.exp(diag[:j+1])
    assert np.max(abs(chars))<=1+1e-13
    assert x**count<1e-31
    chi=(1-x)*(x**np.arange(count)@chars)
    no_loss=(1-x**4)/(1+x**4)
    lost=x**4-(1-x)*(x*math.exp(-a))**4/(1-x*math.exp(-a))
    assert abs(chi-no_loss)<=2*lost+1e-14
    return chi


def calculate():
    cfg=read(HERE/"inputs.json")
    dev=read(HERE/cfg["device"])
    src=read(HERE/cfg["cargo"])
    prep=read(HERE/cfg["warm_receiver"])
    times=cfg["pulse_durations_s"]
    threshold=1+max(cfg["calibrated_receiver_numbers"])
    lifetime=src["common_population_lifetime_s"]
    f=dev["f0_Hz"]*math.sqrt(8*(1+4*dev["lambda"]))
    xs=[math.exp(-dev["Planck_Js"]*f/(dev["Boltzmann_J_per_K"]*T))
        for T in dev["temperatures_K"]]
    mod=prep["total_number_modulus"]
    eta=src["relative_phase_visibility"]
    survive=math.exp(-sum(times)/lifetime)
    a=times[2]/lifetime
    phi=1-a/(a+1j*math.pi)
    one=1-phi*(1-np.exp(-a-1j*math.pi))
    out=[]
    for T,x in zip(dev["temperatures_K"],xs):
        mean=x/(1-x)*math.exp(-sum(times[:2])/lifetime)
        start_x=mean/(1+mean)
        linear=(1-start_x)/(1-start_x*one)
        four=fourth_order_characteristic(start_x,a)
        tail=x**threshold
        d=cfg["normalized_choi_trace_distance_upper_on_each_sector"]
        canonical=min(1.,2*d)*(1-tail)+tail
        r=threshold-1
        rare=(1-x)*x**r/(1-x**mod)
        first=math.ceil(math.log(.05)/math.log1p(-rare))
        # Bound is for ideal classifiers; actual flag errors and readout matter.
        grade=prep["full_classification_error_probability_upper"]
        conditional_bad=min(1.,(rare*x**mod+grade)/max(1e-300,rare-grade)) if rare>grade else 1.
        fitted=2*(d+xs[0]**mod)*(1-tail)+tail
        values=[survive*(1+eta*c.real)/2 for c in (1+0j,linear,four)]
        fourth_power_switch_work=(dev["Planck_Js"]/(2*times[2]))*mean**4*.5*math.exp(-sum(times[:2])/lifetime)*(-math.expm1(-5*a))
        out.append({"T_K":T,"unprobed_initial_thermal_weight":tail,
                    "trace_distance_bound_with_exact_sectors":canonical,
                    "trace_distance_bound_with_ideal_cold_modulo_calibration":fitted,
                    "residue3_probability_per_attempt":rare,
                    "attempts_95pct_for_one_residue3":first,
                    "conditional_residue3_contamination_bound_with_registered_flag_error":conditional_bad,
                    "F_no_contact_linear_Kerr_fourth_order":values,
                    "auxiliary_fourth_order_net_switch_work_J":fourth_power_switch_work})
    return {"four_sector_chi_certificate":out,"total_survival":survive}


def match(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            match(x[k],y[k])
    elif isinstance(x,list) and x and isinstance(x[0],dict):
        assert len(x)==len(y)
        for a,b in zip(x,y):
            match(a,b)
    else:
        np.testing.assert_allclose(x,y,rtol=2e-11,atol=0.)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=calculate()
    if parser.parse_args().check:
        match(result,read(HERE/"independent_results.json"))
        print("3701 independent finite-contact, thermal tomography coverage and higher-sector counterexample passed")
    else:
        print(json.dumps(result,indent=2))
