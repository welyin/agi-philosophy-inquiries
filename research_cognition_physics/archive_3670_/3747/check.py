"""Conditional instrument bound, feedback restart and microwave/SET use."""
import argparse
import itertools
import json
import math
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent

def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))

def bell_bound(p, q):
    return (1 + math.sqrt(p*q) + math.sqrt((1-p)*(1-q))) / 2

def first_guess(p, q, dim):
    late = (1-p)*(1-q)**(dim-1)
    correct, work = [], []
    for target in range(dim):
        correct.append(p*(1-q)**target/(1-late))
        survival = sum((1-q)**k if k <= target else (1-q)**(k-1)*(1-p)
                       for k in range(dim))
        work.append(survival/(1-late))
    return correct, work

def failed_test(correct, hit, false, n):
    return 1-(correct*(1-false)**n+(1-correct)*(1-hit)**n)

def run():
    data = read("inputs.json")
    o, v, design = data["original"], data["later"], data["design"]
    p, ep = v["p"]
    q, eq = v["q"]
    dim, n = v["D"], v["confirmation_checks"]
    correct, work = first_guess(p,q,dim)
    mean = sum(correct)/dim
    r = failed_test(mean,p,q,n)
    targetwise = [failed_test(x,p,q,n) for x in correct]
    # Uniform lower/upper envelope with p and q independent in the two stages:
    # first-guess correctness grows with p, falls with q at every position.
    lo = sum(first_guess(p-ep,q+eq,dim)[0])/dim
    hi = sum(first_guess(p+ep,q-eq,dim)[0])/dim
    err = [failed_test(hi,p-ep,q-eq,n), failed_test(lo,p+ep,q+eq,n)]
    obs = v["restart_approx"]
    eff_q = 1-((1-obs-(1-mean)*(1-p)**n)/mean)**(1/n)
    needed_guess = ((1-obs)-(1-p)**n)/((1-q)**n-(1-p)**n)
    mixture_late = (correct[0]-needed_guess)/(correct[0]-correct[-1])
    assert abs(mixture_late*targetwise[-1]+(1-mixture_late)*targetwise[0]-obs) < 1e-12
    def correct_from_work(mean_work, hit, false):
        return (1-false*mean_work)/(1-false/hit)
    for right, probes in zip(correct,work):
        assert abs(correct_from_work(probes,p,q)-right)<1e-14
    measured_work = v["search_steps_reported_approx"]
    right_from_work = correct_from_work(measured_work,p,q)
    required_work = (1-needed_guess*(1-q/p))/q
    work_box = [measured_work-1, measured_work+1]
    # For fixed work > 1/p the correct probability decreases in all three
    # arguments. Allow confirmation hit and false rates a separate error box.
    right_upper = correct_from_work(work_box[0],p-ep,q-eq)
    right_lower = correct_from_work(work_box[1],p+ep,q+eq)
    visible = bell_bound(p,q)
    # Kraus vectors of efficient diagonal weak measurement; stronger back-action
    # with a private copy of the initial basis label preserves both outcome rates.
    efficient = ((math.sqrt(p)+math.sqrt(q))**2 +
                 (math.sqrt(1-p)+math.sqrt(1-q))**2)/4
    assert abs(efficient-visible)<1e-14
    pump = {}
    for k in design["pump_steps"]:
        left = (1-o["one_way_pump_probability_approx"])**k
        pump[str(k)] = {"upper_level_survival":left,"bare_return_upper":(1+math.sqrt(left))**2/4,
                        "same_populations_phase_erased_return":(1+left)/4}
    shots = v["search_steps_reported_approx"]
    rr = v["RR_repetitions"]*dim
    windows = (shots+n)/(1-obs)
    tones = (shots+n*(dim-1))/(1-obs)
    return {"original":{
                "read_windows_approx_per_two_state_assignment":o["ESR_frequencies_per_code_read"]*o["shots_per_frequency_approx"],
                "unrecovered_one_way_pump_illustration":pump},
            "one_bit_from_later_device":{"nominal_Bell_return_upper":visible,
                "range_with_reported_input_halfwidths":[bell_bound(p+ep,q-eq),bell_bound(p-ep,q+eq)],
                "same_binary_record_entirely_dephased_example":.5,
                "loss_conservative_six_state_sufficient_threshold":(2*bell_bound(p-ep,q+eq)+1)/3,
                "random_independent_uniform_six_state_trials_one_sided":
                    math.ceil(math.log(1/design["false_tail_probability"])/(2*design["statistical_halfwidth"]**2))},
            "later_device_uniform_independent_model":{"first_guess_correct":mean,
                "first_guess_correct_by_position":correct,"mean_search_windows":sum(work)/dim,
                "rejection_prediction":r,"calibration_box_enclosure":err,"reported_approximate_rejection":obs,
                "reported_minus_nominal":obs-r,"rejection_range_over_initial_positions":[min(targetwise),max(targetwise)],
                "required_effective_confirmation_false_positive_given_uniform":eff_q,
                "required_correct_guess_given_same_confirmation":needed_guess,
                "last_position_weight_in_first_last_mixture":mixture_late},
            "prior_free_search_cost_check":{"reported_approximate_search_windows":measured_work,
                "correct_from_mean_search_cost":right_from_work,
                "reject_from_reported_search_cost":failed_test(right_from_work,p,q,n),
                "required_mean_search_cost_for_reported_rejection":required_work,
                "illustrative_mean_search_cost_box":work_box,
                "reject_enclosure_with_cost_and_calibration_boxes":[
                    failed_test(right_upper,p-ep,q-eq,n),failed_test(right_lower,p+ep,q+eq,n)]},
            "later_reported_resource_account":{"RR_windows_and_single_chirps":rr,
                "AR_estimated_windows_including_restarts":windows,
                "AR_estimated_ESR_chirps_including_restarts":tones,
                "RR_over_AR_windows":rr/windows,"RR_over_AR_chirps":rr/tones}}
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=run()
    if parser.parse_args().check:
        compare=runpy.run_path(str(HERE.parent/"3728"/"check.py"))["compare"]
        compare(result,read("results.json"))
        print("PASS 3747 old-reference return, state ordering, collective confirmation and counted controls")
    else:
        print(json.dumps(result,indent=2))
