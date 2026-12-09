"""GALLEX daughter normalization, calorimetric subtraction and held-out captures."""
import argparse
from itertools import product
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf8"))


def box(row):
    return row[0]-row[1], row[0]+row[-1]


def extent(values):
    values = tuple(values)
    return [min(values), max(values)]


def calculate(cfg):
    h = cfg["h_historical_keV"]
    line = cfg["gamma_line_keV"]
    branch = cfg["historical_gamma_prob"]
    u = h - line * branch
    watt = cfg["eV_J"] * 1e18  # keV times PBq
    t_half = cfg["half_life_days"] * cfg["days_to_s"]
    mass_per_initial_watt = t_half / (2 * math.log(2) * cfg["c_m_s"]**2) * 1e6
    out = {"historical_residual_keV":u, "fraction_from_line":line*branch/h}
    for i in range(2):
        vrow, grow, hrow, ge = (cfg[key][i] for key in
                                 ("v_BNL", "gamma_Karlsruhe", "cal_table", "ge_equivalent"))
        v, gamma, heat = vrow[0], grow[0], hrow[0]
        diff = lambda ah, ag: h*ah - line*branch*ag
        si = lambda ah, ag, av: diff(ah, ag)/av
        ci = list(product(box(hrow),box(grow),box(vrow)))
        ph = watt*h*heat
        emitted = watt*cfg["Q_keV"]*v
        lifted = 1.1*v  # same gamma and heat under a different scale and per-event inputs
        assert math.isclose((u*(diff(heat,gamma)/(u*lifted)) +
                            line*branch*gamma/lifted)*lifted, heat*h)
        out[f"source_{i+1}"] = {
            "daughter_based_nominal_heat_W":watt*h*v,
            "daughter_only_heat_range_W":extent(watt*a*b for a,b in
                product(box(vrow),(h-cfg["h_unc_keV"],h+cfg["h_unc_keV"]))),
            "watt_equivalent_of_final_table_calorimetry":ph,
            "branch_inferred_from_line_over_daughter":branch*gamma/v,
            "branch_box":extent(branch*ag/av for ag,av in product(box(grow),box(vrow))),
            "observed_line_subtracted_heat_keV_per_decay":si(heat,gamma,v),
            "line_subtracted_heat_box":extent(si(*p) for p in ci),
            "activity_from_heat_minus_line_assuming_fixed_u_PBq":diff(heat,gamma)/u,
            "same_activity_box":extent(diff(ah,ag)/u for ah,ag in product(box(hrow),box(grow))),
            "ge_over_daughter":ge[0]/v,
            "ge_over_daughter_box":extent(a/b for a,b in product(box(ge),box(vrow))),
            "ge_over_alternate_lab_daughter":ge[0]/cfg["v_Karlsruhe"][i][0],
            "power_converted_from_atomic_mass_difference_W":emitted,
            "escaping_power_under_full_visible_collection_W":emitted-ph,
            "mass_loss_first_half_life_mg_heat_retained_or_removed":[
                (emitted-ph)*mass_per_initial_watt, emitted*mass_per_initial_watt],
            "mass_difference_from_stored_heat_mg":ph*mass_per_initial_watt
        }
    ge = cfg["ge_equivalent"]
    vs = cfg["v_BNL"]
    transfer = lambda a1,v1,v2: a1 * v2 / v1
    out["second_source_from_first_empirical_capture"]={
        "predicted_source_equivalent_PBq":transfer(ge[0][0],vs[0][0],vs[1][0]),
        "prediction_box":extent(transfer(*row) for row in product(box(ge[0]),box(vs[0]),box(vs[1]))),
        "observed_box":box(ge[1])
    }
    k = (cfg["days_to_s"]*1e15*cfg["number_density_Ga71_cm3"] *
         cfg["nominal_weighted_capture_cm2"]*cfg["mean_path_nominal_cm"])
    rounded_k = k
    k = cfg["actual_capture_factor_second_per_day_per_PBq"]
    predictions = []
    common_factor = []
    for time,y,lo,hi in cfg["second_runs"]:
        p = k*vs[1][0]*2**(-time/cfg["half_life_days"])
        predictions.append(p)
        common_factor.append([(y-lo)/p,(y+hi)/p])
    t1, y1, _, e1 = cfg["second_runs"][2]
    t2, y2, e2, _ = cfg["second_runs"][-1]
    time_ratio = 2**(-(t2-t1)/cfg["half_life_days"])
    out["second_seven_runs"]={
        "rounded_uniform_geometry_rate":rounded_k,
        "endpoint_time_ratio_S144_over_S140":time_ratio,
        "width_multiplier_two_runs_touch":(y2-time_ratio*y1)/(e2+time_ratio*e1),
        "atoms_day_per_PBq_at_EOB":k,
        "predictions":predictions,
        "inside_printed_stat_width_nominal": [
            y-lo<=p<=y+hi for p,(_,y,lo,hi) in zip(predictions,cfg["second_runs"])],
        "individual_scale_boxes_at_nominal_geometry":common_factor,
        "intersection_endpoints":[max(b[0] for b in common_factor),min(b[1] for b in common_factor)]
    }
    new_boxes = [tuple(v/p for v in box(row)) for row,p in
                 zip(cfg["later_pulse_shape_2010_same_seven"],predictions)]
    out["same_seven_after_2010_pulse_selection"] = {
        "intersection_scale":[max(a for a,b in new_boxes),min(b for a,b in new_boxes)],
        "inside_fixed_prediction":[a<=1<=b for a,b in new_boxes]
    }
    power, power_err = cfg["heat_first_revised_W"]
    v, ev = cfg["v_BNL"][0]
    out["published_revised_heater"] = {
        "watts":power, "watts_unc":power_err,
        "energy_per_decay_keV":power/(watt*v),
        "energy_box_keV":extent(p/(watt*a) for p,a in
                                product((power-power_err,power+power_err),(v-ev,v+ev)))
    }
    fg, fa = .99,.80
    transfer = .02
    genergy = branch*line
    alt = fa+transfer*genergy/u
    assert 0<=alt<=1
    assert math.isclose(fg*genergy+fa*u, (fg-transfer)*genergy+alt*u)
    out["equal_heat_different_absorption"]={
        "gamma_and_other_fractions":[[fg,fa],[fg-transfer,alt]],
        "common_heat_keV":fg*genergy+fa*u,
        "changed_route_keV_per_decay":transfer*genergy
    }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(read("inputs.json"))
    if args.check:
        expected = read("results.json")
        # Both interpreters implement IEEE doubles; allow a few ulps in libm.
        def same(a,b):
            if isinstance(a, dict):
                return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
            if isinstance(a, (list,tuple)):
                return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
            return math.isclose(a,b,rel_tol=2e-13,abs_tol=1e-15)
        assert same(result,expected)
        print("3727 thermal/line subtraction, geometry and seven captures OK")
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
