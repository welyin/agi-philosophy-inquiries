"""One pionless-EFT current on Sun and detector, and observables with pp rate removed."""
import argparse
import itertools
import json
import math
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def compute():
    v = read("inputs.json")
    a, b = v["pp_NNLO"]
    e0 = v["ell_reference"]
    ell, de = v["ell_reactor"]
    lo, hi = ell-de, ell+de
    k = v["SNO_NC_slope"]
    sol = v["solar_HZ"]
    be0, b0 = sol["Be_reference_billion"], sol["B_reference_million"]
    u, w = sol["log_slopes"]["S11"]
    ratio = w/u
    obs, stat_l, stat_h, sys_l, sys_h = v["SNO_measured_million"]
    be, bs, bl, bh = v["Be_measured_billion"]

    def nd(e):
        return 1 + k*(e-e0)

    def row(e):
        s = ((a+b*e)/(a+b*e0))**2
        prop = s**w
        return {"source_scale":s, "B_source_ratio":prop, "NC_detector_ratio":nd(e),
                "net_ratio":prop*nd(e), "equiv_million":b0*prop*nd(e)}

    def from_be(x,e):
        return b0*(x/be0)**ratio*nd(e)

    ds = 2*b/(a+b*e0)
    ds17 = sol["log_slopes"]["S17"]
    other = {name:bb-ratio*bc for name,(bc,bb) in sol["log_slopes"].items()}
    assert abs(other["S11"]) < 1e-14
    # Hold inferred 7Be and SNO fixed by compensating their two responses.
    new_l = e0+1
    ds17_comp = nd(new_l)**(-1/other["S17"])
    S11comp = ds17_comp**(-ds17[0]/u)
    assert abs(S11comp**u*ds17_comp**ds17[0]-1) < 1e-12
    assert abs(S11comp**w*ds17_comp**ds17[1]*nd(new_l)-1) < 1e-12

    # Keep the pp thermal matching itself and vary two other solar reactions.
    th = math.log(row(new_l)["source_scale"])
    be34, b34 = sol["log_slopes"]["S34"]
    be17, b17 = ds17
    rhs1, rhs2 = -u*th, -w*th-math.log(nd(new_l))
    det = be17*b34-be34*b17
    log17 = (rhs1*b34-be34*rhs2)/det
    log34 = (be17*rhs2-b17*rhs1)/det
    assert abs(u*th+be17*log17+be34*log34) < 1e-14
    assert abs(w*th+b17*log17+b34*log34+math.log(nd(new_l))) < 1e-14
    structures = {}
    old = read("../3732/inputs.json")
    for name, slopes in sol["structure_log_slopes_S11_S17_S34"].items():
        base = old["solar_models"]["GS98"][name][0]
        delta_value = base*math.expm1(sum(x*y for x,y in zip(slopes,(th,log17,log34))))
        structures[name] = {"absolute_difference": delta_value,
                            "fraction_of_observational_width": abs(delta_value)/old["data_holdouts"][name][1]}
        if name == "r_CZ":
            structures[name]["shift_km"] = delta_value*old["scales"]["solar_radius_km_nominal"]

    book = v["Borexino"]
    sx = sum(l["p"]*l["sx"] for l in book["lines"])
    delta = sum(l["p"]*(l["se"]-l["sx"]) for l in book["lines"])
    n,dn = book["electrons_per_100ton"]
    rate, rs, rl, rh = book["two_line_cpd"]
    seconds = 86400
    C = seconds*1e9*book["cross_section_unit_cm2"]
    cap = read("../3731/results.json")["solar_day_audit"]
    phi_min = rate/(C*n*(sx+delta*cap["vacuum_cap_central"]))
    min_good = (rate-rs-rl)/(C*(n+dn)*(sx+delta*cap["vacuum_cap_in_reactor_input_box"]))
    def p_required(e,x,actual_rate,ne):
        inferred_be = be0*(x/(b0*nd(e)))**(1/ratio)
        return (actual_rate/(C*ne*inferred_be)-sx)/delta

    obslo, obshi = obs-math.hypot(stat_l,sys_l), obs+math.hypot(stat_h,sys_h)
    arange = [p_required(e,x,R,N) for e,x,R,N in itertools.product(
              (lo,hi),(obslo,obshi),(rate-rs-rl,rate+rs+rh),(n-dn,n+dn))]
    m = v["historical_B16_shape_comparison"]
    return {"source_and_NC":{"matched_log_derivatives_per_fm3":{"S11":ds,"B_source":w*ds,
                         "NC":k,"combined":k+w*ds},"registered_scenarios":
                         {str(e):row(e) for e in (lo,0,ell,e0,e0+1,hi)},
                         "ratio_if_threshold_shift_substituted_for_thermal_in_historical_update":
                         (m["T_averaged_rate_ratio"]/m["Szero_ratio"])**w},
            "holdout":{"SNO_nominal_cross_section_million":[obslo,obs,obshi],
                       "B_from_Be_exponent":ratio, "nominal_Be_transfer_million":from_be(be,ell),
                       "Be_and_reactor_outer_box_only":[from_be(be-bs-bl,lo),from_be(be+bs+bh,hi)],
                       "residual_nuclear_environment_slopes":other, "compensating_ratio_S17":ds17_comp,
                       "compensating_ratio_thermal_pp":S11comp,
                       "same_Be_NC_with_matched_pp":{"S17_scale":math.exp(log17), "S34_scale":math.exp(log34),
                                                     "helioseismic_holdouts":structures},
                       "S17_single_width_relative_change_allowed":sol["S17_uncertainty"]},
            "direct_two_line_terrestrial_mix_test":{"weighted_nue_minus_nux":delta,"weighted_nux":sx,
                   "central_lower_bound_Be_billion_day_only":phi_min,
                   "central_lower_bound_NC_million_day_only":from_be(phi_min,ell),
                   "favorable_inputs_lower_bound_NC_million_day_only":from_be(min_good,lo),
                   "active_rate_weighted_survival_implied_by_centers":p_required(ell,obs,rate,n),
                   "effective_survival_box_from_observations_conditional_on_stellar_slices":
                       [min(arange),max(arange)]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    values = compute()
    if parser.parse_args().check:
        compare = runpy.run_path(str(HERE.parent/"3728"/"check.py"))["compare"]
        compare(values,read("results.json"))
        print("PASS 3734 matched nuclear scheme, stellar feedback, two-line readout")
    else:
        print(json.dumps(values,indent=2))
