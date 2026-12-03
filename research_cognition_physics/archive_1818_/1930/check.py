"""Translate KLOE's published fits and integrate the unsmeared proper-time kernel."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def source_limits(bound):
    delta = bound/(1+bound**2)
    return {"omega_from_reported_BR":bound,"ordered_probability":[.5-delta,.5+delta],
            "phase_abs_deg":math.degrees(2*math.atan(bound)),
            "squared_overlap_antisymmetric_min":1/(1+bound**2)}


def exp_integral(k, lo, hi):
    return (cmath.exp(-k*lo)-cmath.exp(-k*hi))/k


def window(lo, hi, visibility, long_rate, frequency):
    population = exp_integral(1,lo,hi) + exp_integral(long_rate,lo,hi)
    coherence = exp_integral((1+long_rate)/2-1j*frequency,lo,hi)
    return population.real-2*visibility*coherence.real


def calculate(data):
    new, old = data["zeta_SL_new_stat_sys"],data["zeta_SL_old_stat_sys"]
    vmin = 1-data["zeta_SL_upper90"]
    path_bias = math.sqrt(1-vmin**2)
    cap = data["even_branch_upper90_rounded"]
    br,br_err = data["BR_phi_SL_2020"]
    r = data["original_1929"]["source_modulus_ratio"]
    min_omega = abs((r-1)/(r+1))
    possible_v = 2*r/(1+r*r)
    assert min_omega > math.sqrt(cap/(br-br_err)) and possible_v < vmin
    # The same product of amplitudes at the measured endpoints despite two initial weights.
    observed = [math.sqrt(.8)*.5,math.sqrt(.2)]
    other = [math.sqrt(.5)*math.sqrt(.4)]*2
    assert max(abs(x-y) for x,y in zip(observed,other)) < 2e-15
    conservative_difference = abs(old[0]-new[0])
    stat = math.hypot(old[1],new[1])
    # Independent stat samples. Systematic covariance unspecified; no joint likelihood.
    d = data["proper_time_inputs"]
    g, f = d["tauS_s"]/d["tauL_s"],d["tauS_s"]*d["delta_m_over_hbar_per_s"]
    windows = data["true_windows_tauS"]
    bands = {}
    for name,v in [("incoherent",0),("equal_readout_1929_moduli",possible_v),
                   ("old_fit_then_frozen",1-old[0]),("new_90_edge",vmin),
                   ("new_fit",1-new[0]),("pure_antisymmetric",1)]:
        vals = [window(lo,hi,v,g,f) for lo,hi in windows]
        denominator = window(0,12,v,g,f)
        bands[name] = {"fractions_of_true_0_to_12":[x/denominator for x in vals],
                       "first_over_second":vals[0]/vals[1]}
    # Independent midpoint integration of original two-route squared moduli over |dt|.
    for v in [0,possible_v,1]:
        for lo,hi in windows:
            n = 10000
            step = (hi-lo)/n
            total = 0.
            for i in range(n):
                t = lo+(i+.5)*step
                a = cmath.exp(-t/2)
                b = cmath.exp((-g/2-1j*f)*t)
                total += step*(v*abs(a-b)**2+(1-v)*(abs(a)**2+abs(b)**2))
            assert abs(total-window(lo,hi,v,g,f)) < 1e-8
    return {"pure_ordered_source_in_published_omega_model":source_limits(math.sqrt(cap/br)),
            "BR_denominator_lower_by_one_marginal_width_sensitivity":source_limits(math.sqrt(cap/(br-br_err))),
            "ordered_2_to_1_moduli":{"minimum_omega":min_omega,"BR_even_for_quoted_BR_odd_at_minimum":br*min_omega**2},
            "two_path_SL_fit_only":{"real_visibility_lower":vmin,"effective_weaker_weight_lower":(1-path_bias)/2,
                 "max_optimal_history_marker_distinguishability_including_prior":path_bias,
                 "modulus_path_ratio_window":[math.sqrt((1-path_bias)/(1+path_bias)),math.sqrt((1+path_bias)/(1-path_bias))],
                 "unmodified_1929_visibility_max_if_read_in_this_basis":possible_v,
                 "equal_visible_amplitudes_indistinguishable_witness":observed},
            "later_statistically_independent_run":{"old_minus_new_zeta":conservative_difference,
                 "stat_sigma_difference":stat,"shared_systematics_difference_sd_bounds":[abs(old[2]-new[2]),old[2]+new[2]],
                 "sd_difference_if_stat_systematic_independent":[stat,math.hypot(stat,old[2]+new[2])]},
            "ideal_true_time_kernel":{"gammaL_tauS":g,"delta_m_tauS_over_hbar":f,"windows_tauS":windows,"predictions":bands}}


def tidy(value):
    if isinstance(value,dict):
        return {k:tidy(v) for k,v in value.items()}
    if isinstance(value,list):
        return [tidy(v) for v in value]
    return round(value,12) if isinstance(value,float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    result = tidy(calculate(data))
    rendered = json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    out = HERE/"results.json"
    if args.check:
        if json.loads(out.read_text(encoding="utf-8")) != result:
            raise SystemExit("Stored results differ.")
    else:
        out.write_text(rendered,encoding="utf-8")
    print("1930 KLOE cross-check OK",hashlib.sha256(rendered.encode()).hexdigest()[:12])
