"""Finite-time two-gap thermometry on the accelerated successor's material clock."""
import argparse
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def materials(p, shared):
    spectrum = np.zeros((2, 2, 2, 2))
    for x, y in product(range(2), repeat=2):
        prob = (p if x else 1-p) * (p if y else 1-p)
        z = x if shared else y
        spectrum[x,z,1-x,1-z] += prob
    assert all(sum(index) == 2 for index in zip(*np.nonzero(spectrum)))
    return spectrum


def spectrum_gate(pair_prob, duration, rate):
    # Local sectors are ordered (reference bit, probe bit).
    angle = rate*duration
    one = np.eye(4,dtype=complex)
    one[1:3,1:3] = [[math.cos(angle),-1j*math.sin(angle)],
                     [-1j*math.sin(angle),math.cos(angle)]]
    joint = np.kron(one,one)
    assert np.linalg.norm(joint.conj().T@joint - np.eye(16)) < 1e-13
    quanta = np.diag([j.bit_count() for j in range(16)])
    assert np.linalg.norm(joint@quanta - quanta@joint) < 1e-13
    ports = {}
    for start, name in [(0,"up"),(1,"down")]:
        counts = np.zeros(3)
        for x,y in product(range(2),repeat=2):
            k = 8*x+4*start+2*y+start
            for i,prob in enumerate(abs(joint[:,k])**2):
                changes = int(bool(i&4) != bool(start)) + int(bool(i&1) != bool(start))
                counts[changes] += pair_prob[x,y]*prob
        assert math.isclose(counts.sum(),1,abs_tol=2e-14)
        ports[name]=counts.tolist()
    return ports


def calculate():
    c=read("inputs.json")
    r=read(c["thermal_calibration"])
    d,p,beta = r["gap_KG"],r["p"],r["beta"]
    assert abs(math.log((1-p)/p)/d-beta)<3e-11
    g=math.pi/(2*read(c["weak_exchange"])["detuned"]["pi_over_2g_optional_1863_geom_time"])
    radius=c["radius"]
    assert math.isclose(1/radius,read(c["accelerated_receiver"])["boost_normalization"])
    max_duration=radius*(c["record_deadline_rapidity"]-c["contact_start_rapidity"])
    duration=c["proper_contact_duration"]
    assert 0<duration<max_duration
    eff=math.sin(g*duration)**2
    odds=p/(1-p)
    all_cases={}
    eps=c["multiplicative_rate_precision"]
    alpha=c["simultaneous_failure_probability"]
    for shared in [False,True]:
        four=materials(p,shared)
        pair=four.sum(axis=(2,3))
        means=[float(np.take(four,1,axis=i).sum()) for i in range(4)]
        assert np.allclose(means,[p,p,1-p,1-p])
        ports=spectrum_gate(pair,duration,g)
        up,down=ports["up"][2],ports["down"][2]
        assert math.isclose(up,pair[1,1]*eff**2,rel_tol=2e-14)
        assert math.isclose(down,pair[0,0]*eff**2,rel_tol=2e-14)
        ratio=up/down
        assert math.isclose(ratio,odds if shared else odds**2,rel_tol=2e-14)
        trials=math.ceil(3*math.log(8/alpha)/(eps**2*min(up,down,p*eff,(1-p)*eff)))
        z= -math.log1p(-0.95)
        all_cases["shared" if shared else "independent"]={
            "slot_occupations":means,"total_number_with_probability_one":2,
            "pair_prob_00_01_10_11":pair.ravel().tolist(),
            "up_and_down_probs_for_zero_one_two_changes":ports,
            "pair_odds":ratio,"pair_inverse_temperature_KG":-math.log(ratio)/(2*d),
            "minimum_trials_for_one_upup_with_95_percent_probability":math.ceil(z/-math.log1p(-up)),
            "sufficient_trials_per_setting_for_four_rates_relative_error":trials}
    log_half_separation=abs(math.log(odds))/2
    bound=6*(-math.log1p(-eps))
    assert bound<log_half_separation
    geom_per_kg=read(c["energy_length"])["new_static_fixture"]["geometry_length_per_KG_energy"]
    hbar=read(c["action_clock"])["action_length_squared"]
    ideal_beta=2*math.pi*radius*geom_per_kg/hbar
    thermal=read(c["actual_preparation"])["heat_unit_from_actual_1857_conditioned_six"]
    paid=read(c["source"])["source"]
    mismatch=2*p*(1-p)
    blind_trials=math.ceil(math.log(alpha)/math.log1p(-mismatch))
    return {"direct_source_holdout":{"probability_two_named_slots_differ_if_independent":mismatch,
            "probability_two_named_slots_differ_if_shared":0,
            "trials_for_at_least_one_difference_at_95pct":blind_trials,
            "false_shared_probability_at_those_trials":(1-mismatch)**blind_trials},
            "local_thermometer":{"gap_KG":d,"beta_per_KG":beta,"odds":odds,
            "one_cell_up_down":[p*eff,(1-p)*eff],"gate_transfer":eff,
            "proper_duration":duration,"proper_time_remaining":max_duration-duration,
            "maximum_gate_transfer_using_whole_window":math.sin(g*max_duration)**2},
            "two_materials":all_cases,"two_compare":{"abs_log_ratio_separation":2*log_half_separation,
            "bound_on_abs_error_log_R2_minus_2log_R1":bound},
            "ready_cost":{"mean_four_four_sources_for_two_thermal_selectors":2/thermal["single_gap_heat_unit_given_actual_two_four_parents"],
            "mean_four_four_sources_for_two_paid_rungs_given_blank_slots":2/paid["P_paid_X_per_four_four"],
            "paid_energy_in_four_prepared_slots_KG":2*d},
            "ideal_vacuum_comparator":{"inverse_temperature_per_KG":ideal_beta,
            "log_gap_odds":-ideal_beta*d,"radius_for_this_material_beta":beta*hbar/(2*math.pi*geom_per_kg)}}


def normalized(x):
    if isinstance(x,float):
        return float(f"{x:.12g}")
    if isinstance(x,dict):
        return {k:normalized(v) for k,v in x.items()}
    if isinstance(x,list):
        return [normalized(v) for v in x]
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=normalized(calculate())
    payload=json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    if args.check:
        assert result==read("results.json"), "stored values differ"
    else:
        (HERE/"results.json").write_text(payload,encoding="utf-8")
    print("1871 verified",sha256(payload.encode()).hexdigest()[:12])
