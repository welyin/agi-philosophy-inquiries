"""Check the finite optical cavity memory independently of steady susceptibility."""
import argparse
import cmath
import json
import math
import runpy
from pathlib import Path

D = Path(__file__).parent
def read(name):
    return json.loads((D/name).read_text(encoding="utf-8"))

def support_kernel(freq, half_width, duration, steps):
    # Fourier-Laplace transform of the positive-lag autocorrelation of sin^2(pi t/T).
    dt = duration/steps
    k = 2*math.pi/duration
    total = 0j
    for i in range(steps+1):
        t = i*dt
        corr = ((duration-t)*(1+.5*math.cos(k*t))+1.5*math.sin(k*t)/k)/(1.5*duration)
        weights = 1 if i==0 or i==steps else (4 if i%2 else 2)
        total += weights*corr*cmath.exp(complex(-half_width,freq)*t)
    return total*dt/3

def evaluate():
    inp = read("inputs.json")
    old = read("../3736/inputs.json")
    source = old["rails"]
    # Optical and mechanical frequencies in rad/ns; time in ns.
    w = 2*math.pi*source["A"]["GHz"]
    K = 2*math.pi*1.47/2
    T = 1e9*inp["example_flat_pulse_s"]
    loss = -math.log1p(-source["A"]["pr"])
    side = [-K,0,K]
    def response(steps):
        def J(freq):
            return support_kernel(freq,K,T,steps) if steps else 1/complex(K,-freq)
        a0 = 2*(J(0)-J(-2*w)).real
        phase, damping = [],[]
        for y in side:
            arm, reverse = J(y), J(y-2*w)
            phase.append(loss*(arm+reverse).imag/a0)
            damping.append(loss*2*(arm-reverse).real/a0)
        return {"phase":phase, "calibrated_damping":damping, "odd":phase[-1]-phase[0]}
    slow, pulsed, refined = response(0),response(32768),response(65536)
    assert max(abs(x-y) for x,y in zip(pulsed["phase"],refined["phase"])) < 1e-9
    # A norm-preserving antiunitary flip of charge/mode conventions flips all reported
    # phases together. Our sign convention uses pump minus cavity, matching the protocol.
    k2 = (2*math.pi/T)**2/3
    energy = [(K*K+(s-w)**2+k2)/(K*K+w*w+k2) for s in side]
    dphase = refined["odd"]
    beat = abs(source["A"]["GHz"]-source["B"]["GHz"])*1e3
    dt_ps = dphase/(2*math.pi*beat*1e6)*1e12
    V = inp["fringe_visibility_assumed"]
    coin_gap = V*math.sin(dphase/2)
    n_sign = math.ceil(2*math.log(1/.05)/coin_gap**2)
    n_zero = math.ceil(8*math.log(1/.05)/coin_gap**2)
    write = sum(x["eta"]*x["pb"] for x in source.values())
    readout = sum(x["eta"]*x["pr"]*x["n_in_run"][0]+x["dark_read"] for x in source.values())
    mean_g = read("../3736/results.json")["model"]["observed_half_sum"]
    two_p = write*readout*mean_g
    days = inp["design_retained_counts"]*inp["period_s"]/(two_p*86400)
    return {"intracavity_amplitude_decay_ns":1/K,
            "steady":slow,"sine_squared_40ns":refined,
            "pulse_minus_steady_relative":dphase/slow["odd"]-1,
            "finite_fluence_input_photon_ratios_far_on_near":energy,
            "shape_derivative_norm_squared_per_norm_squared_per_ns2":k2,
            "differential_read_clock_skew_equivalent_ps":dt_ps,
            "bias_budget_ps_for_ten_percent_of_phase":dt_ps/10,
            "finite_phase_coin_signed_mean":coin_gap,
            "n_for_sign_Hoeffding_equal_midpoint":n_sign,
            "n_for_zero_vs_positive_Hoeffding_each_error_005":n_zero,
            "twofold_scenario":{"write_click_probability":write,"read_click_probability":readout,
                                "measured_control_fringe_half_sum":mean_g,"predicted_rate_per_trial_proxy":two_p,
                                "ratio_to_published_threefold_rate":two_p/inp["triple_success_per_trial"],
                                "live_days_for_registered_counts_given_unity_additional_acceptance":days,
                                "minimum_extra_acceptance_to_finish_in_23_live_days":days/old["effective_days"]}}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    r=evaluate()
    if p.parse_args().check:
        compare=runpy.run_path(str(D.parent/"3728"/"check.py"))["compare"]
        compare(r,read("independent_results.json"))
        print("PASS 3738 finite pulse, timing reference and twofold resource comparison")
    else:
        print(json.dumps(r,indent=2))
