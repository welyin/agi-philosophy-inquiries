"""Eliminate a static mass from two readings; audit a finite thermal receipt menu."""
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
def load(p):
    return json.loads((HERE/p).read_text(encoding="utf-8"))


d = load("inputs.json")
near, far = d["scaled_radii"]
def lapse_square(r, mu, curvature):
    return 1-2*mu/r-curvature*r*r/3


def invert(z, tide):
    a = far**3/near
    curvature = 3*((1-far*far*tide)*z-1+a*tide)/(a-near*near)
    mu = far**3*(tide-curvature/3)/2
    return curvature, mu


def geometry():
    horizon = load(d["exterior"])["diagnostics"]
    rows = []
    for scale in d["two_chart_scales"]:
        curvature = scale**2*d["vacuum_curvature_in_old_coordinates"]
        for branch in horizon[str(scale)]["branches"]:
            mu = branch["mu_in_material_chart"]
            z = lapse_square(near,mu,curvature)/lapse_square(far,mu,curvature)
            tide = 2*mu/far**3+curvature/3
            actual, fitted = invert(z,tide)
            assert abs(actual-curvature)<1e-13 and abs(fitted-mu)<1e-15
            vals = [invert(z+sign*d["squared_clock_ratio_error"],tide+s*d["signed_radial_tide_error"])
                    for sign in (-1,1) for s in (-1,1)]
            error = max(abs(c-curvature) for c,_ in vals)
            assert curvature>2*error+1e-13
            r3 = d["likelihood_check_third_radius"]
            held = lapse_square(r3,mu,curvature)/lapse_square(far,mu,curvature)
            rows.append({"scale":scale,"mass_parameter":mu,"clock_squared":z,
                         "signed_radial_tide":tide,"recovered_curvature":actual,
                         "worst_corner_error_plus_roundoff":error+1e-13,
                         "third_to_outer_squared_clock_ratio":held})
    return rows


def receipts(mass, cells, false_receipt_error):
    ratio = load(d["spectrum"])["electron_MeV"]*1e6/mass
    p1, p2 = [r["flag"] for r in load(d["actual_histories"])["cases"]]
    b = cells
    dp = d["history_population_error"]
    w = ratio*d["electron_load_max_multiplier"]
    absolute = w*(p1+dp)/(4096*b)
    differential = w*(p1-p2+2*dp)/(4096*b)
    need = math.floor(w*(p1+dp)/(4096*d["allocated_J_over_b0"]))+1
    eff = d["capture_efficiency_common_lower"]
    e = false_receipt_error
    gap = eff*(p1-p2-2*dp)/b-2*e
    var_sum = (p1+p2+2*dp)/b+2*e
    n = math.ceil(var_sum/(d["sampling_risk"]*gap**2))
    assert 0<gap<1e-9 and (p1+dp)/b < d["old_absolute_ticket_error"]
    return {"registered_mass_ratio":ratio,"cells_exceeding_absolute_budget":need,
            "cells":cells,"lightest_mass_eV":mass,"rate_systematic_error":e,
            "J_budget_passed": bool(absolute<d["allocated_J_over_b0"]),
            "absolute_J_over_b0_upper":absolute,"history_difference_J_over_b0_upper":differential,
            "rare_hit_probabilities_at_perfect_efficiency":[p1/b,p2/b],
            "signed_contrast_lower_with_registered_errors":gap,
            "sufficient_trials_per_history_to_get_sign":n,
            "times_old_absolute_ticket_floor_exceeds_larger_hit":d["old_absolute_ticket_error"]/(p1/b),
            "occupied_cap_cell_energy_in_b0_units_if_unspread":w/4096}


if __name__ == "__main__":
    nominal_mass = load(d["spectrum"])["neutral_lightest_eV"]
    old = load(d["five_low_energy_spectra"])
    cases = dict(old["same_two_tensor_mixed_type_I_and_II"])
    cases.update(old["at_identical_signed_CP_and_identical_charged_and_oscillation_inputs"])
    assert len(cases) == 5
    old_cells = d["cells"]
    old_error = d["per_history_unconditional_false_receipt_error"]
    nominal = receipts(nominal_mass, old_cells, old_error)
    assert nominal["J_budget_passed"]
    size = [receipts(case["low"]["masses_eV"][0], old_cells, old_error)["cells_exceeding_absolute_budget"] for case in cases.values()]
    common_cells = 1 << (max(size)-1).bit_length()
    shared_error = old_error*old_cells/common_cells
    five = {}
    for name, case in cases.items():
        mass = float(case["low"]["masses_eV"][0])
        small = receipts(mass, old_cells, old_error)
        large = receipts(mass, common_cells, shared_error)
        assert not small["J_budget_passed"] and large["J_budget_passed"]
        five[name] = {"scale_relative_to_nominal_for_fixed_old_unit":nominal_mass/mass,
                      "vacuum_sensitivity_multiplier":(nominal_mass/mass)**2,
                      "original_small_store":small,"common_enlarged_store":large}
    out = {"exterior_clock_and_tide":geometry(),"finite_dilution":nominal,
           "shared_stock_for_all_five_points":common_cells,"five_frozen_low_mass_points":five}
    s = json.dumps(out,indent=2)+"\n"
    (HERE/"results.json").write_text(s,encoding="utf-8")
    print(s)
