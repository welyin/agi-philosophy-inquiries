"""Re-evaluate Maisi sample A, published PRL (not early preprint)."""
import argparse
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent


def read(name):
    return json.loads((BASE / name).read_text(encoding="utf-8-sig"))


def calculate(data):
    p, original, u, new = (data[k] for k in ("parameters", "original", "units", "proposal"))
    e, kb = u["e_C"], u["kB_J_per_K"]
    volume = math.prod(p["length_nm"])*1e-27
    dos, sigma = p["normal_D_per_J_m3"], p["normal_Sigma_W_per_m3_K5"]
    delta = p["gap_ueV"]*e*1e-6
    G = sum(1/(r*1000) for r in p["R_kohm"])/2
    single = G/(2*e**2*dos*volume)
    leading = sigma*delta**2*4/(12*u["zeta5"]*dos**2*kb**5*volume)
    def Nstar(T):
        return math.sqrt(2*math.pi)*dos*volume*math.sqrt(delta*kb*T)*math.exp(-delta/(kb*T))
    lo, hi = p["bath_K"], delta/kb
    assert Nstar(lo) < 2 < Nstar(hi)
    for _ in range(80):
        mid = (lo+hi)/2
        if Nstar(mid) < 2:
            lo = mid
        else:
            hi = mid
    t2 = (lo+hi)/2
    subleading = leading*(1+7*kb*t2/(4*delta))
    # Independent evaluation of the two-term heat expression from eq. (4).
    theta = kb*t2
    heat = math.pi*volume*sigma/(3*u["zeta5"]*kb**5)*(
        theta*delta**4 + 1.75*theta**2*delta**3)*math.exp(-2*delta/theta)
    assert math.isclose(subleading, heat/(2*delta), rel_tol=2e-14)
    rate, b = original["single_pair_kHz"]*1e3, original["pair_break_bound_kHz"]*1e3
    qp = original["single_tunnel_fit_kHz"]*1e3
    qpratio = leading/single
    assert math.isclose(qpratio, sigma*delta**2*4*e**2/(6*u["zeta5"]*dos*kb**5*G), rel_tol=2e-15)
    trials = {}
    for us in new["delays_us"]:
        duration = us*1e-6
        survival = math.exp(-rate*duration)
        with_background = (b + rate*math.exp(-(rate+b)*duration))/(rate+b)
        fractions = new["phonon_receiver_fractions"]
        q = [(1-survival)*g for g in fractions]
        separation = abs(q[0]-q[1])
        assert survival <= with_background < 1
        trials[str(us)] = {"ideal_survival":survival,"survival_if_background_at_bound":with_background,
                "first_phonon_detection_probabilities":q,
                "marked_energies_per_trial_ueV":[2*p["gap_ueV"]*f for f in q],
                "max_equal_probability_half_width":separation/2,
                "trials_one_sided_Hoeffding_at_midpoint":math.ceil(2*math.log(1/new["single_arm_misclassification_limit"])/separation**2)}
    return {"A":{"volume_m3":volume,"per_contact_effective_R_kohm":1e-3/G,"kBT_ueV":kb*p["bath_K"]/e*1e6,
                 "unconstrained_thermal_qp_BCS_count":Nstar(p["bath_K"]),
                 "zero_T_odd_charge_window_e":[.5*(1+p["gap_ueV"]/p["Ec_ueV"]),1.5-.5*p["gap_ueV"]/p["Ec_ueV"]]},
            "rates":{"single_prediction_kHz":single/1000,"single_fit_kHz":qp/1000,
                     "single_prediction_over_fit_minus_one":single/qp-1,
                     "two_qp_effective_parameter_K":t2,"leading_pair_prediction_kHz":leading/1000,
                     "two_term_pair_prediction_kHz":subleading/1000,"pair_inferred_kHz":rate/1000,
                     "volume_free_leading_ratio":qpratio,"inferred_rate_ratio":rate/qp,
                     "leading_pair_kHz_when_odd_rate_calibrated":qpratio*qp/1000,
                     "common_volume_multiplier_required_by_odd":single/qp,
                     "common_volume_multiplier_required_by_pair_leading":leading/rate,
                     "best_single_volume_worst_relative_discrepancy":abs(single/qp-leading/rate)/(single/qp+leading/rate)},
            "energy":{"recombination_quantum_ueV":2*p["gap_ueV"],"corresponding_GHz":2*delta/u["h_Js"]*1e-9,
                      "quiescent_gap_energy_input_bound_aW":2*delta*b*1e18,
                      "two_excitation_fraction_bound_in_even_static_model":b/(b+rate),
                      "static_even_current_bound_fA":4*e*qp*b/(rate+b)*1e15},
            "prospective_isolated_pair":trials}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(read("inputs.json"))
    if args.check:
        def same(a,b):
            if isinstance(a,dict):
                return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
            if isinstance(a,list):
                return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
            return math.isclose(a,b,rel_tol=2e-13,abs_tol=1e-34)
        assert same(result,read("results.json"))
        print("3770 main check passed")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))
