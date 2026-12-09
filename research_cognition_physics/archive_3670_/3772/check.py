"""Conditional transition rates in mHz; first use of data is prespecified by protocol.md."""
import argparse
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent


def load(name):
    return json.loads((BASE / name).read_text(encoding="utf-8-sig"))


def logmean(a,b):
    if a == b:
        return a
    return (a-b)/math.log1p((a-b)/b)


def reverse(inward, zero_bias_rate):
    # L(inward,outward) = zero_bias_rate, unique by monotonicity.
    lo, hi = inward, max(inward,zero_bias_rate)*2
    assert inward <= zero_bias_rate
    while logmean(inward,hi) < zero_bias_rate:
        hi *= 2
    for _ in range(80):
        mid = (lo+hi)/2
        if logmean(inward,mid) < zero_bias_rate:
            lo = mid
        else:
            hi = mid
    return (hi+lo)/2


def calculate(d):
    rates, c, t = d["rates_mHz"],d["conditions"],d["time_readout"]
    u,v = rates["ec_LtoR"], rates["ec_RtoL"]
    x, obs = rates["car_in"], rates["heldout_car_out"]
    ec, car = logmean(u,v), logmean(x,obs)
    est = reverse(x,ec)
    assert math.isclose(logmean(x,est),ec,rel_tol=1e-13)
    dr = c["rounding_sensitivity_mHz"]
    low = reverse(x+dr,logmean(u-dr,v-dr))
    high = reverse(x-dr,logmean(u+dr,v+dr))
    f = abs(car-ec)/(ec+car)
    assert math.isclose(car*(1-f),ec*(1+f))
    s_ec, e_ec = c["ec_slope_per_ueV_s"]
    s_car, e_car = c["car_slope_per_ueV_s"]
    kb = c["kB_ueV_per_K"]
    thermal = c["twoelectron_saturation_electronic_mK"]*kb/1000
    def inferred_T(rate, slope, u):
        return {"mK":rate/(slope*kb),
                "slope_only_one_sigma_box_mK":[rate/((slope+u)*kb),rate/((slope-u)*kb)]}
    cut_rows = {}
    sigma, alpha = t["detector_jitter_ms"],t["pooled_area_ms"]
    for k in t["cut_sigmas"]:
        kept = math.erf(k/math.sqrt(2))
        width = 2*k*sigma
        cut_rows[str(k)] = {"full_width_ms":width,"correlated_acceptance":kept,
                            "pooled_correlated_purity":alpha*kept/(alpha*kept+width)}
    gap_hz = abs(est-obs)/1000
    live = d["planning"]["normal_95_z"]**2*(obs/1000)/gap_hz**2
    return {"logmeans_mHz":{"EC":ec,"CAR":car,"CAR_over_EC":car/ec},
            "reverse_holdout":{"predicted_mHz":est,"observed_mHz":obs,
                "observed_minus_predicted_mHz":obs-est,"min_common_relative_perturbation_of_four_rates":f,
                "prediction_from_0p5mHz_boxes":[low,high],
                "observed_box_mHz":[obs-dr,obs+dr],
                "reverse_only_live_hours_for_95_halfwidth_equal_residual":live/3600},
            "joint_thermal":{"EC_energy_release_magnitude_over_kBT":math.log(v/u),
                "CAR_energy_release_magnitude_over_kBT":math.log(obs/x),
                "energy_release_magnitudes_at_50mK_ueV":[thermal*math.log(v/u),thermal*math.log(obs/x)],
                "EC_slope_implied_T":inferred_T(ec,s_ec,e_ec),"CAR_slope_implied_T":inferred_T(car,s_car,e_car),
                "base_zero_rates_at_fixed_50mK_mHz":[thermal*s_ec*1000,thermal*s_car*1000],
                "slope_difference_per_ueV_s":s_car-s_ec,"rss_slope_difference_u_if_independent":math.hypot(e_ec,e_car)},
            "detector":{"g2_pooled_zero_delay":1+alpha/(math.sqrt(2*math.pi)*sigma),"cuts":cut_rows},
            "same_charge_different_spin":{"incoherent_antiparallel_mixture_XX":0,"singlet_XX":-1,
                                        "both_ZZ":-1}}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    r=calculate(load("inputs.json"))
    if args.check:
        def same(a,b):
            if isinstance(a,dict):
                return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
            if isinstance(a,list):
                return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
            return math.isclose(a,b,rel_tol=2e-13,abs_tol=1e-16)
        assert same(r,load("results.json"))
        print("3772 main check passed")
    else:
        print(json.dumps(r,indent=2,ensure_ascii=False))