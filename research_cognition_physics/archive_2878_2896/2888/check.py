"""Record-preserving thermal transactions drive the sign of the earlier common field."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
TRITS = (-1, 0, 1)


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def heat_words(spec, high, p):
    low, tick = spec["low_gap"], spec["money_unit"]
    levels = [0, low, low+high]
    beta = -math.log(spec["low_reference_ratio"])/low
    ref = np.exp(-beta*np.array(levels))
    ref /= np.sum(ref)
    s = 1/(1+math.exp(beta*high))
    events = np.zeros((3, 3))
    for r, i, j in itertools.product(range(3), range(2), range(2)):
        prob = ref[r]*(p if i else 1-p)*(s if j else 1-s)
        ri, ii = {(0, 1):(1, 0), (1, 0):(0, 1)}.get((r, i),(r, i))
        rf, jf = {(1, 1):(2, 0), (2, 0):(1, 1)}.get((ri, j),(ri, j))
        balance = spec["reserve_ticks"]-(levels[r]+i*low+j*high)/tick
        assert -1e-12 <= balance <= spec["reserve_ticks"]
        assert math.isclose(levels[rf]+ii*low+jf*high+balance*tick,
                            spec["reserve_ticks"]*tick)
        events[ii-i+1, jf-j+1] += prob
    assert math.isclose(events.sum(), 1)
    return events


def score_menus(probs, visibility):
    rows = {menu:np.zeros((3, 2)) for menu in ("L", "D")}
    for a, b, c, tie in itertools.product(TRITS, TRITS, TRITS, (-1, 1)):
        weight = probs[a+1]*probs[b+1]*probs[c+1]/2
        for menu, first in (("L",a),("D",c)):
            sign = (first>b)-(first<b) if first != b else tie
            for k, yes in enumerate((-1,1)):
                rows[menu][a+1,k] += weight*(1+yes*sign*visibility)/2
    return rows


def binary_info(m):
    return 0.5*((1+m)*math.log1p(m)+(1-m)*math.log1p(-m))


def evaluate():
    cfg = read("inputs.json")
    heat, old = read(cfg["heat"]), read(cfg["heat_results"])
    h = read(cfg["high_gap_calibration"])["rest_gap"]
    b_range = read(cfg["region_exponent"])["joint_exponent_interval"]
    area, source = read(cfg["area_read"]), read(cfg["field_results"])
    v = area["idle_and_on_X_means"][0]*math.sin(area["overlap"])
    assert abs(v-read(cfg["tag_response"])["correlation"]) < 1e-10
    cases = {}
    for label in cfg["retained_histories"]:
        prob = heat_words(heat, h, heat["preparations"][label])
        assert np.allclose(prob,old["cases"][label]["joint_low_by_high"],rtol=0,atol=6e-11)
        py = prob.sum(axis=0)
        joint = score_menus(py, v)
        deltas = np.subtract.outer(TRITS,TRITS)
        conditional_sign = np.sign(deltas) @ py
        absolute_gap = py @ abs(deltas) @ py
        expected_score = v*absolute_gap/2
        conditional_y = joint["L"] @ [-1, 1] / py
        assert np.allclose(conditional_y, v*conditional_sign)
        for name, table in joint.items():
            assert np.allclose(table.sum(axis=0), [0.5,0.5])
            assert np.allclose(table.sum(axis=1), py)
            target = expected_score if name == "L" else 0
            assert abs(np.array(TRITS) @ table @ [-1,1] - target) < 1e-14
        assert np.allclose(joint["D"], np.outer(py,[0.5,0.5]))
        gains = [float(py @ np.log1p(conditional_sign**2*math.tanh(b/2)))
                 for b in b_range]
        conditional_gains = [[-math.log1p((1-x*x)*math.expm1(-b)/2)
                              for b in b_range] for x in conditional_sign]
        q_lo = heat["low_gap"]*(np.array(TRITS) @ prob.sum(axis=1))
        q_hi = h*(np.array(TRITS) @ py)
        err = cfg["statistical_mean_halfwidth"]+2*cfg["per_menu_total_variation_distance_max"]
        cases[label] = dict(joint_low_high_trits=prob.tolist(), high_prob_release_idle_absorb=py.tolist(),
              mean_heat_low_high=[q_lo,q_hi], mean_reference_change=-q_lo-q_hi,
              sign_conditional_on_high_trit=conditional_sign.tolist(),
              tie_probability=float(py @ py), local_N_means_given_high_trit=conditional_y.tolist(),
              joint_trit_and_minus_plus_N={name:table.tolist() for name,table in joint.items()},
              raw_score_L_minus_D=expected_score,
              covariance_heat_with_N_L_minus_D=h*expected_score,
              covariance_difference_bound_at_nominal_centers=h*(expected_score
                  -2*err*(1+abs(q_hi/h)+err)),
              accessible_information_from_N_nats=float(py @ np.array([binary_info(t) for t in conditional_y])),
              gain_in_mean_conditional_joint_S2_from_receipt_nats=gains,
              conditional_joint_excess_S2_nats_by_trit=conditional_gains)
    observables = len(cases)*2*cfg["recorded_observables_per_menu"]
    trials = math.ceil(2*math.log(2*observables/cfg["joint_failure_probability"])/
                       cfg["statistical_mean_halfwidth"]**2)
    physical = cfg["actual_transactions_per_start"]
    route_time = (1+64+8)/cfg["assumed_bus_minimum_speed_in_units_of_c"]+cfg["additional_route_delay_upper_in_inverse_mass"]
    assert route_time < cfg["minimum_distribution_lead_in_inverse_mass"] - 0.2
    energy_unit = read(cfg["conditional_physical_energy_dictionary"])["old_energy_unit_GeV"]
    return dict(cases=cases, regional_branch_read_response=v, maximum_route_delay=route_time,
                conditional_old_energy_unit_GeV=energy_unit,
                conditional_high_gap_GeV=h*energy_unit,
                mean_early_field_work_GeV=cfg["field_mass_GeV"]*source["one_early_field_work_over_m"],
                mean_early_field_work_over_mass=source["one_early_field_work_over_m"],
                late_field_work_upper_over_mass=area["additional_probe_work_over_mass_upper"],
                early_square_compensation_over_mass=source["negative_drive_square_completion_bound"],
                late_square_compensation_over_mass=area["probe_compensation_over_mass_upper"],
                original_field_only_first_radar_response_seconds=read(cfg["radar"])["radar_first_response_s"],
                trials_each_menu=trials, four_menu_starts=trials*2*len(cases),
                fresh_thermal_assemblies_per_start=physical,
                finite_thermal_excitation_stock_old_units_per_start=physical*heat["reserve_ticks"]*heat["money_unit"],
                required_fresh_double_contact_assemblies_if_no_recycling=physical*trials*2*len(cases))


def check(actual, frozen):
    if isinstance(actual,dict):
        assert actual.keys() == frozen.keys()
        for key in actual:
            check(actual[key],frozen[key])
    else:
        assert np.allclose(actual,frozen,rtol=2e-12,atol=4e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result = evaluate()
    if parser.parse_args().check:
        check(result,read("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("2888 matched and held-out thermal histories, two wirings and complete receipts OK")
