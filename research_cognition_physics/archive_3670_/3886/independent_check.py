"""Ground-state red-sideband and signed-recoil benchmarks on the mixed Ca pair."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.laguerre import laggauss
from numpy.polynomial.legendre import leggauss

HERE=Path(__file__).resolve().parent


def sideband(eta_i, eta_f, omega, lifetime, order):
    cos_theta,weights=leggauss(order)
    decay_time,delay_weight=laggauss(order)
    mu=eta_i**2+(eta_f*cos_theta[:,None])**2-2*eta_i*eta_f*cos_theta[:,None]*np.cos(omega*lifetime*decay_time)
    w=weights[:,None]*delay_weight[None,:]/2
    assert abs(w.sum()-1)<1e-12
    mean=float(np.sum(w*mu))
    pn=np.exp(-mu)
    probability=0.
    p1=float(np.sum(w*pn*mu))
    for n in range(1,16):
        pn=pn*mu/n
        probability+=float(np.sum(w*pn))*math.sin(math.pi*math.sqrt(n)/2)**2
    assert max(mu.flat)<0.04
    return mean,p1,probability


def calculate(x):
    m=np.array(x["logic_spectroscopy_mass_numbers"])
    scale=np.diag(m**-0.5)
    values,vectors=np.linalg.eigh(scale@np.array([[2,-1],[-1,2]])@scale)
    participation=vectors[1,:]**2
    nu=x["mode_low_Hz"]*np.sqrt(values/values[0])
    M=m[1]*x["u_kg_nominal"]
    f_i=x["h_J_s"]/(2*M*(x["laser_wavelength_nm"]*1e-9)**2)
    f_f=x["h_J_s"]/(2*M*(x["blue_emission_wavelength_nm"]*1e-9)**2)
    branches=[]
    for share,f in zip(participation,nu):
        eta_i=math.sqrt(share*f_i/f)
        eta_f=math.sqrt(share*f_f/f)
        args=(eta_i,eta_f,2*math.pi*f,x["excited_lifetime_ns"]*1e-9)
        mean,p1,rsb=sideband(*args,32)
        assert np.allclose([mean,p1,rsb],sideband(*args,48),rtol=1e-11,atol=1e-14)
        assert abs(mean-(eta_i**2+eta_f**2/3))<1e-12
        branches.append({"frequency_Hz":float(f),"44Ca_fraction":float(share),"eta_abs":eta_i,
                         "eta_blue":eta_f,"mean_quanta_per_event":mean,"one_quantum_probability":p1,
                         "ideal_pi_rsb_probability":rsb,"mean_energy_over_h_Hz":mean*f})
    assert math.isclose(sum(row["mean_energy_over_h_Hz"] for row in branches),f_i+f_f/3)
    cd=x["cat"]
    X=4*cd["n"]*cd["noise_per_s"]*(2*cd["prep_us"]/3+cd["wait_us"])*1e-6
    shrink=math.exp(-X)
    sigmaX=X*math.sqrt((cd["n_sigma"]/cd["n"])**2+(cd["noise_per_s_sigma"]/cd["noise_per_s"])**2+
                       ((2*cd["prep_us_sigma"]/3)/(2*cd["prep_us"]/3+cd["wait_us"]))**2)
    data=x["direct_sideband"]
    benchmark=branches[0]["ideal_pi_rsb_probability"]
    rate=x["P_to_S_probability_article"]
    odd_sq_mean=4*(2-rate)/rate**2-4/rate+1
    full_lower=rate*benchmark
    full_upper=full_lower+(odd_sq_mean-rate)*branches[0]["eta_abs"]**2+(1-rate)*branches[0]["eta_blue"]**2/3
    return {"modes":[*branches],"recoil_abs_blue_over_h_Hz":[f_i,f_f],
            "conditional_single_blue_rsb_vs_on_off":{"raw_observed_difference":data["difference"],
                        "ideal_benchmark":benchmark,"observed_minus_ideal":data["difference"]-benchmark,
                        "effective_factor_if_purely_multiplicative":data["difference"]/benchmark},
            "optical_pump_complete_only":{"mean_total_absorptions":1/rate,"P_ge_two":1-rate,
                         "mean_additional_IR_scattering_cycles":(1-rate)/rate,
                         "ideal_ground_state_low_mode_click_bounds_arbitrary_phases":[full_lower,full_upper]},
            "phase":{"odd_period_ns":1e9/nu[0],"even_period_ns":.5e9/nu[0],
                     "half_period_reverses_signed_low_mode_mean_but_preserves_energy":True,
                     "one_blue_mean_directed_kick_in_low_mode_displacement_units":branches[0]["eta_abs"]},
            "cat_independent_noise":{"predicted_factor":shrink,"linear_sigma_if_uncorrelated":shrink*sigmaX,
                    "author_Ay_observed_minus_predicted":cd["observed_Ay"]-cd["author_Ay_prediction"],
                    "independent_sigma_for_difference_if_applicable":math.hypot(cd["observed_Ay_sigma"],cd["author_Ay_prediction_sigma"])}}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-11,abs_tol=2e-13)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--write",action="store_true")
    ap.add_argument("--source",type=Path)
    args=ap.parse_args()
    cfg=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    if args.source:
        assert hashlib.sha256(args.source.read_bytes()).hexdigest()==cfg["author_version_sha256"]
    result=calculate(cfg)
    out=HERE/"independent_results.json"
    if args.write:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        assert same(result,json.loads(out.read_text(encoding="utf8")))
        print("3886 independent OK")
