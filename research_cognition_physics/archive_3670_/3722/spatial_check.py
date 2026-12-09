"""Map a calibrated spatial force moment to an out-of-sample stopping probability."""
from pathlib import Path
import argparse
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent


def no_click(a, gamma, eta, n, horizon):
    quadratic = 2 * eta * a
    linear = gamma + quadratic
    source = gamma*n + (1-eta)*a
    discriminant = math.sqrt(linear**2 + 4*quadratic*source)
    positive = 2*source / (linear + discriminant)
    negative = -(linear + discriminant)/(2*quadratic)
    ratio = (n - positive)/(n - negative)
    survival = math.exp(-eta*a*(1+2*positive)*horizon)
    return survival * (1-ratio)/(1-ratio*math.exp(-discriminant*horizon))


def calculate():
    settings = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    design = settings["spatial_holdout"]
    spatial = json.loads((HERE/design["power_from"]).read_text(encoding="utf8"))["2012"]
    rb = json.loads((HERE/settings["rb_scale"]).read_text(encoding="utf8"))["values"]
    hf = rb["h_Js"] * rb["frequency_Hz"]
    n = 1/math.expm1(hf/(rb["kB_J_K"]*rb["initial_T_uK"]*1e-6))
    eta = settings["per_color_counter_efficiency"]
    gamma = math.tau * rb["native_linewidth_Hz"]
    horizon = design["deadline_s"]
    scope = {}
    for name, row in spatial["site_count_cases"].items():
        amin, amax = [x*design["mean_cavity_photons"]/hf for x in row["on_axis_point_site_power_interval_W"]]
        models = {}
        for modes in [1,2]:
            # In independent channels a first click anywhere stops the shared gate.
            probs = [no_click(a/modes,gamma,eta,n,horizon)**modes for a in [amax,amin]]
            assert 0 < probs[0] < probs[1] < 1
            models[str(modes)] = {"timeout_interval":probs,
                                  "early_blank_replay_interval":[(1-p*p)/2 for p in reversed(probs)]}
            eta_lo, eta_hi = design["counter_efficiency_sensitivity"]
            models[str(modes)]["wider_counter_efficiency_timeout_box"] = [
                no_click(amax/modes,gamma,eta_hi,n,horizon)**modes,
                no_click(amin/modes,gamma,eta_lo,n,horizon)**modes
            ]
        gap = models["2"]["timeout_interval"][0] - models["1"]["timeout_interval"][1]
        scope[name] = {"net_light_quanta_per_second":[amin,amax], "effective_channels":models,
                       "guaranteed_timeout_gap_two_minus_one":gap,
                       "per_candidate_strict_systematic_halfwidth_limit_for_disjoint_intervals":max(gap,0)/2}
    return scope


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=5e-12,atol=1e-14)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        compare(result,json.loads((HERE/"spatial_results.json").read_text(encoding="utf8")))
        print("PASS: geometry to closed-loop timeout for one and two jump channels")
    else:
        print(json.dumps(result,indent=2))
