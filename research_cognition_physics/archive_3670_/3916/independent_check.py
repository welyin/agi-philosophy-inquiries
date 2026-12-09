"""Two-island backaction seen by an independently controlled probe flux."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT=Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf8"))


def simulate(peak, T, omega, periods, resolution, flux, state):
    # Interaction picture with the independently clocked dark paths.
    N=periods*resolution
    dt=T/N
    times=(np.arange(N)+0.5)*dt-T/2
    g=(1+np.cos(2*np.pi*times/T))/2
    b=flux*np.cos(omega*times)
    h=peak*g*np.exp(1j*omega*times)*np.expm1(1j*b)
    angle=np.abs(h)*dt
    cos=np.cos(angle)
    off=-1j*np.sinc(angle/np.pi)*h*dt
    upper, lower=state
    max_p=abs(lower)**2
    for c,z in zip(cos,off):
        upper,lower=c*upper-z.conjugate()*lower,z*upper+c*lower
        max_p=max(max_p,abs(lower)**2)
    out=np.array([upper,lower])
    assert abs(np.linalg.norm(out)-1)<2e-10
    L=np.vdot(state,out)
    # Global norm bound for time-ordered evolution with midpoint-held generators.
    e=abs(flux)
    m0=peak*e
    m1=peak*e*(np.pi/T+2*omega)
    m2=peak*e*(2*(np.pi/T)**2+4*np.pi*omega/T+(4+e)*omega**2)
    bound=T*dt**2*(m2/24+m0*m1/6)+T*dt**3*m1**2/32
    return {"visibility":float(abs(L)),"overlap_phase_rad":float(np.angle(L)),
            "operator_error_bound":float(bound),"steps":N,
            "all_time_receiver_population_upper_bound":float(max_p+2*(bound+m0*dt)),
            "final_receiver_population_in_test_branch":float(abs(lower)**2)}


def calculate(d):
    bridge=read(d["bridge"])
    q=read(d["charge_scale"])["charge_quantum_C"]
    pulse=read(d["requested_pulse"])
    T=pulse["duration_s"]
    f=pulse["carrier_Hz"]
    target=pulse["early_strength"]
    J=bridge["x_for_a_finite_drive"]*bridge["g_Hz_per_dimensionless_x"][0]
    peak=2*math.pi*J
    k=peak*T/4
    ratio=target/k
    p=ratio**2/(2*(1+math.sqrt(1-ratio**2)))
    eps=d["bandpass_population_cap"]
    assert 0<p<eps<.5
    psi=np.array([math.sqrt(1-p),1j*math.sqrt(p)])
    assert math.isclose(2*abs(psi[0]*psi[1])*k,target)
    pointwise={}
    for discrim in d["record_trace_distance_examples"]:
        pointwise[str(discrim)]=q*peak*2*math.sqrt(eps*(1-eps)*(1-discrim**2))*1e12
    periods=round(T*f)
    assert math.isclose(periods,T*f)
    test=simulate(peak,T,2*math.pi*f,periods,d["steps_per_microwave_period"],
                  d["test_flux_radians"],psi)
    coarser=simulate(peak,T,2*math.pi*f,periods,d["steps_per_microwave_period"]//2,
                     d["test_flux_radians"],psi)
    assert abs(test["visibility"]-coarser["visibility"]) < (test["operator_error_bound"]
                                                               +coarser["operator_error_bound"])
    gap=1-test["visibility"]-test["operator_error_bound"]-2*d["example_Ramsey_visibility_absolute_error"]
    assert gap>0
    strict=simulate(peak,T,2*math.pi*f,periods,2*d["steps_per_microwave_period"],
                    d["low_disturbance_test_flux_radians"],psi)
    strict_gap=1-strict["visibility"]-strict["operator_error_bound"]-2*d["low_disturbance_example_visibility_error"]
    assert strict["all_time_receiver_population_upper_bound"]<eps and strict_gap>0
    return {"island_J_Hz":J,"target_early_peak_pA":4*q*target/T*1e12,
            "current_operator_norm_peak_pA":peak*q*1e12,
            "minimum_receiver_population_to_deliver_peak":p,
            "max_mean_peak_pA_by_record_trace_distance_at_one_percent":pointwise,
            "maximum_record_trace_distance_allowed_for_target_at_1percent":
                math.sqrt(1-ratio**2/(4*eps*(1-eps))),
            "compensating_bias_magnitude_microvolt":1e6*6.62607015e-34*abs(f-bridge["total_pinned_gap_Hz"])/q,
            "quadrature_eigenvalue":k,"in_phase_mean":target,
            "in_phase_variance":k*k-target*target,"quadrature_variance":k*k,
            "in_phase_variance_lower_bound_with_adjustable_envelope_peak_at_one_percent":
               target**2*(1/(4*eps*(1-eps))-1),
            "two_window_small_probe":test,
            "example_model_visibility_separation_after_errors":gap,
            "strict_one_percent_probe":strict,"strict_probe_separation_after_errors":strict_gap}


def verify(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x: verify(x[key],y[key])
    else: assert math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-11),(x,y)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    r=calculate(read("independent_inputs.json"))
    if args.check:
        verify(r,read("independent_results.json"))
        print("3916 independent current, record and finite flux checks passed")
    else:
        print(json.dumps(r,indent=2))
