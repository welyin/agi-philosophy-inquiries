"""Transfer harmonics in a rhombus and two-time resolution for real charge arrivals."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def calculate():
    d = read("independent_inputs.json")
    q = read(d["shared_device"])["charge_quantum_C"]
    np.testing.assert_allclose(q,2*d["SI_e"],rtol=1e-12)
    fundamental = d["SI_h"]*d["drive_Hz"]/q
    residual = d["relative_fundamental_residual_upper"]
    df = math.asin(residual)/math.pi
    # Assumes equal normalization of both flux settings and no additive Fourier leakage.
    amplitude = [(1-residual)/(1+residual),(1+residual)/(1-residual)]
    for frac in (0.49,0.5,0.51):
        for mismatch in (0.,0.02,0.04):
            combined = ((1+mismatch)*np.exp(1j*np.pi*frac)
                        +(1-mismatch)*np.exp(-1j*np.pi*frac))/2
            predicted = mismatch**2+(1-mismatch**2)*math.sin(math.pi*(frac-.5))**2
            np.testing.assert_allclose(abs(combined)**2,predicted,atol=1e-15)
    # In the charge basis exp(i n phi) takes a single hop of n array units.
    for n in (1,2):
        psi = np.zeros(11); psi[5]=1
        arr = np.roll(psi,n)
        assert (np.arange(11)-5)@abs(arr)**2 == n
    f1,f2 = d["design_current_spectrum_f1_Hz"],d["design_current_spectrum_f2_Hz"]
    assert f2==2*f1
    def exponential_at_double(first):
        c = 2*first-1
        return (1+c/(4-3*c))/2
    def fixed_at_double(first):
        return (2*first-1)**2
    R1=d["design_R1"]
    c=2*R1-1
    tau_e=math.sqrt(1/c-1)/(2*math.pi*f1)
    tau_d=math.acos(c)/(2*math.pi*f1)
    np.testing.assert_allclose(exponential_at_double(R1),(1+1/(1+(2*np.pi*f2*tau_e)**2))/2)
    np.testing.assert_allclose(fixed_at_double(R1),(1+math.cos(2*np.pi*f2*tau_d))/2)
    eps=d["design_example_r_halfwidth"]
    models={}
    for name,fn in (("exponential",exponential_at_double),("fixed",fixed_at_double)):
        models[name]={"nominal":fn(R1),"predicted_with_R1_error":[fn(R1-eps),fn(R1+eps)],
            "read_with_both_errors":[fn(R1-eps)-eps,fn(R1+eps)+eps]}
    assert models["fixed"]["read_with_both_errors"][1]<models["exponential"]["read_with_both_errors"][0]
    return {"steps_uV_at_4GHz":[fundamental*1e6,fundamental*1e6/2],
        "fundamental_arm_amplitude_ratio_range":amplitude,"flux_offset_upper_in_Phi0":df,
        "example_offset_upper_in_microtesla":d["full_period_mT"]*1000*df,
        "reference_period_microtesla_from_reported_4p8_and_halving":[4.8,2.4],
        "time_models_mean_ps_at_R1":[tau_e*1e12,tau_d*1e12],"doubled_frequency_R2":models,
        "all_delay_distributions_moment_bounds_at_R1":[c*c,1.],
        "max_resolvable_departure_bound_if_delay_at_most_10ps_at_65kHz":
            (np.pi*65000*1e-11)**2}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=5e-12,atol=1e-16)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    ans=calculate()
    if args.check:
        compare(ans,read("independent_results.json"))
        print("3759 two-port harmonic, finite-frequency and calibration bounds checked")
    else:
        print(json.dumps(ans,indent=2,allow_nan=False))
