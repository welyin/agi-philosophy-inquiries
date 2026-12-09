"""Test repeated true arrivals, neutral memories, correlated tags and time-record loss."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def underfilled(n, target, p):
    return math.fsum(math.comb(n,k)*p**k*(1-p)**(n-k) for k in range(target))


def same_unknown(p0,p1,limits):
    # Outcomes identify the FIRST successful attempt. Two detected basis histories
    # have different likelihoods; one cannot undo this with a mere timestamp reset.
    odds = math.sqrt((1-p0)*(1-p1))
    overlap_factor = math.sqrt(p0*p1)
    cross_index = 1 + math.log(p0/p1)/math.log((1-p1)/(1-p0))
    last_p0_ge_p1 = math.floor(cross_index)
    rows=[]
    for m in limits:
        k = np.arange(m)
        a,b = p0*(1-p0)**k, p1*(1-p1)**k
        used = np.minimum(a,b)
        exact = math.fsum(used)
        j = min(m,last_p0_ge_p1)
        analytic = 1-(1-p1)**j + (1-p0)**j-(1-p0)**m
        np.testing.assert_allclose(analytic,exact,atol=3e-14)
        np.testing.assert_allclose(np.sqrt(a*b).sum(),overlap_factor*(1-odds**m)/(1-odds),atol=3e-14)
        rows.append({"M":m, "first_success_probability_Bell_input":(a.sum()+b.sum())/2,
                     "no_arrival_probability_Bell_input":((1-p0)**m+(1-p1)**m)/2,
                     "exact_heralded_probability_known_time_max":exact,
                     "real_coherence_if_no_filter_all_completed_shots":np.sqrt(a*b).sum()})
    return rows, last_p0_ge_p1, 1-(1-p1)**last_p0_ge_p1+(1-p0)**last_p0_ge_p1


def sign_audit(gamma,m):
    states=[1,-1]
    probs=[(1+m)/2,(1-m)/2]
    singles_common=sum(prob*s*gamma for s,prob in zip(states,probs))
    single_draw=(gamma*m)
    independent=sum(probs[i]*probs[j]*states[i]*states[j]*gamma**2
                    for i,j in itertools.product(range(2),repeat=2))
    common=sum(prob*(s*gamma)**2 for s,prob in zip(states,probs))
    np.testing.assert_allclose(singles_common,single_draw)
    np.testing.assert_allclose(independent,(gamma*m)**2)
    np.testing.assert_allclose(common,gamma**2)
    return {"single_pair_signed_given_arrival_either_model":single_draw,
            "two_pair_product_common_tag":common, "two_pair_product_fresh_tags":independent}


def local_memory_check():
    # D=data's original partner, Q=charged orbital, M=neutral memory.
    init=np.zeros((2,2,2),complex)
    init[0,0,0]=1/math.sqrt(2)
    init[1,1,0]=1j/math.sqrt(2)
    out=init.swapaxes(1,2).copy()
    assert np.linalg.norm(out[:,1,:])==0
    dm=out[:,0,:]
    np.testing.assert_allclose(dm,init[:,:,0])
    np.testing.assert_allclose(dm@dm.conj().T,np.eye(2)/2)


def rounded(obj):
    if isinstance(obj,dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [rounded(a) for a in obj]
    if isinstance(obj,(float,np.floating)):
        return float(f"{obj:.11g}")
    return obj


def compute():
    d=read(HERE/"independent_inputs.json")
    pulse=read(HERE/d["pulse"])
    pointer=read(HERE/d["pointer"])
    row=next(r for r in pulse["pulse_rows"] if r["T_K"]==d["hot_temperature_K"])
    gapped=next(r for r in pulse["hot_holdouts"] if r["name"]=="gapped_register")
    p0,p1=row["leading_arrival_by_input_rail"]
    p=(p0+p1)/2
    m=gapped["trace_nominal"]
    vis_unmarked=gapped["all_trigger_ideal_pulse_witness_nominal_leading"]/m
    gamma=vis_unmarked/p*pointer["minimal_pointer_rail_overlap"]
    assert 0 <= gamma <= 1
    n,need=d["block_triggers"], d["block_successes"]
    miss=underfilled(n,need,d["registered_true_arrival_lower_each_fill_step"])
    bad=d["all_history_corruption_probability_upper"]
    mere_mislabel=n*max(pointer["blank_false_click_and_weak_rail_miss_each"],pointer["strong_rail_miss"])
    assert mere_mislabel<bad
    gh,gt=d["extra_conditional_pair_correlation_calibration_interval"]
    _,mt=gapped["hot_trace_real_interval"]
    delta=d["extra_joint_score_systematic_halfwidth"]+2*bad
    low=(1-miss)*gh**2-delta
    high=(gt*mt)**2+delta
    threshold=d["two_model_threshold"]
    margin=min(low-threshold,threshold-high)
    assert margin>0
    trials=math.ceil(2*math.log(1/d["per_model_stat_failure"])/margin**2)
    same, k, limit=same_unknown(p0,p1,d["separate_repeat_same_unknown_attempts"])
    local_memory_check()
    q=2*d["e_C"]
    return rounded({"single_pass_nominal_p":p,"pointer_weighted_conditional_coherence_if_work_sign_known":gamma,
        "nominal_calibrated_arm_when_filling":sign_audit(gamma,m),
        "all_start_8_fill_probability_floor":1-miss,"pointer_only_union_bound_per_block":mere_mislabel,
        "four_observer_score_common_floor":low,"four_observer_score_independent_ceiling":high,
        "initial_independent_blocks_for_registered_misclassification_each":trials,
        "current_qp_over_pulse_only_pA":q*p/d["pulse_s"]*1e12,
        "actual_plate_charge_after_eight_C":need*q,"actual_plate_voltage_eight_microV":need*q/d["capacitance_F"]*1e6,
        "plate_energy_eight_J":(need*q)**2/(2*d["capacitance_F"]),
        "plate_energy_eight_J_in_units_1e_minus23":(need*q)**2/(2*d["capacitance_F"])*1e23,
        "plate_charge_eight_in_units_of_e":2*need,
        "neutral_output_dimension_exact_eight_independent_qubits":2**need,
        "alternate_same_unknown_retry_finite":same,"alternate_last_attempt_p0_ge_p1":k,
        "alternate_limit_exact_herald_with_permanent_time_record":limit})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=compute()
    if args.check:
        assert result==read(HERE/"independent_results.json")
        print("3767 repeated-source memory, true arrivals and conditional state recovery verified")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
