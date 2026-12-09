"""Traveling-wave charge selection, unmeasured partner, and coherent all-shot tests."""
import argparse
import cmath
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def poisson_tail(mean, first):
    p = math.exp(-mean)*mean**first/math.factorial(first)
    total = p
    for n in range(first+1, first+60):
        p *= mean/n
        total += p
    return total


def coincident_poisson_tail(mu):
    # Exactly the probability of n=m>=2 for two independent coherent beams.
    p = math.exp(-2*mu)*mu**4/4
    total = p
    for n in range(3, 50):
        p *= (mu/n)**2
        total += p
    return total


def standing_pair(u, v):
    # Expand (u a_+^dagger+v a_-^dagger)^2/sqrt(2) in |20>,|11>,|02>.
    return [u*u, math.sqrt(2)*u*v, v*v]


def measure(mu, reciprocal_lower, p_ground, raw_error, shots, failure, steps):
    p11 = math.exp(-2*mu)*mu*mu
    signal_min = p_ground*reciprocal_lower*p11
    extra = coincident_poisson_tail(mu)
    phase_tail = poisson_tail(2*mu, steps)
    phase_error = 2*math.sqrt(phase_tail) + phase_tail
    stat_error = math.sqrt(math.log(4/failure)/(2*shots))
    err = raw_error + phase_error + stat_error
    return {"mean_per_counterpropagating_beam":mu, "target_pair_weight":p11,
            "ideal_joint_difference_min_with_thermal_support":signal_min,
            "ideal_joint_difference_max":p11+extra,
            "all_equal_higher_pairs_weight_max":extra,
            "poisson_probability_total_at_least_phase_steps":phase_tail,
            "phase_discretization_trace_distance_bound_each":phase_error,
            "statistical_jointly_valid_width_per_setting":stat_error,
            "total_absolute_width_per_setting":err,
            "disjoint_from_equal_clicks_margin_both_competitors":signal_min-4*err}


def calculate():
    # Use the forward resolved probability and its norm bound only.
    # No Hamiltonian solver or output for inverse preparations is shared.
    main = json.loads((HERE/"results.json").read_text(encoding="utf-8"))
    spec = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    peak = main["refined"]["opposite_pair_and_shape_vacuum"]
    error = main["refined"]["state_norm_bound_with_analytic_tails"]
    lower = max(0., math.sqrt(peak)-error)**2
    assert lower > .98
    rt = math.sqrt(.5)
    standing_c = standing_pair(rt,rt)
    standing_s = standing_pair(-1j*rt,1j*rt)
    bright = [(c+s)*rt for c,s in zip(standing_c,standing_s)]
    dark = [(c-s)*rt for c,s in zip(standing_c,standing_s)]
    assert abs(bright[1]-1) < 1e-12 and abs(dark[1]) < 1e-12
    # Directly apply the vacuum amplitude to the system tensor partner product.
    paths = []
    for overlap in [1, 0, .3+.4j]:
        partner_s = [overlap, math.sqrt(max(0.,1-abs(overlap)**2))]
        phi = .7
        received = [rt*(standing_c[1]*(i==0)+standing_s[1]*cmath.exp(1j*phi)*v)
                    for i,v in enumerate(partner_s)]
        p = sum(abs(x)**2 for x in received)
        assert abs(p-(1+(cmath.exp(1j*phi)*overlap).real)/2) < 1e-12
        paths.append({"partner_overlap_re_im":[complex(overlap).real, complex(overlap).imag],
                      "phase":phi, "success_fraction_of_bright":p,
                      "conditional_partner_first_basis_probability":abs(received[0])**2/p})
    physical_budget = spec["mode_number_detection_halfwidth"]
    base = {"initial_geometry_ground_fraction_min":.97, "shots_each":1500000,
            "family_probability_of_stat_error_above_limits":.01, "phase_steps_each":20,
            "raw_joint_read_definition_required_halfwidth_each":physical_budget}
    rows = [measure(mu,lower,.97,physical_budget,1500000,.01,20) for mu in (.25,1.)]
    assert rows[0]["disjoint_from_equal_clicks_margin_both_competitors"] < 0
    assert rows[1]["disjoint_from_equal_clicks_margin_both_competitors"] > 0
    return {"reciprocal_yield_lower_from_main_finite_band_norm":lower,
            "beta_min_for_thermal_bare_support":-math.log(.03)/(2*main["omega"]),
            "bright_and_dark_sector_probabilities":
                [[abs(v)**2 for v in state] for state in [bright,dark]],
            "system_partner_projections":paths, "counting_assumptions":base,
            "unconditioned_two_setting_test":rows}


def stable(obj):
    if isinstance(obj,float):
        return float(format(obj,".12g"))
    if isinstance(obj,dict):
        return {k:stable(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [stable(v) for v in obj]
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = stable(calculate())
    target = HERE/"independent_results.json"
    if args.write:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    elif result != json.loads(target.read_text(encoding="utf-8")):
        raise SystemExit("3025 independent results differ")
    else:
        print("3025 independent partner and directional count check OK")
