"""Two-height reaction closure on original clocks and a bounded physical work store."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def expect(x, y):
    np.testing.assert_allclose(x, y, atol=1e-11, rtol=1e-11)


def exact_store_cycle(cfg, step, rest_gap, lapse, aggregate_low_rest):
    # Two positions for the whole apparatus, one excitation on A or B, two named colours.
    bound = cfg["bank_top_index"]
    first = cfg["bank_first_index"]
    base = sum(cfg["winch_baseline_in_bank_quanta"])
    differential = cfg["excited_minus_ground_lift_in_bank_quanta"]
    shifts = [base+x for x in differential]
    state_energy = np.array([[rest_gap, rest_gap],
                             [rest_gap+shifts[0]*step, rest_gap+shifts[1]*step]])
    def total(state):
        position, exciter, n, _, _ = state
        return aggregate_low_rest+state_energy[position, exciter]+n*step

    def lift(state):
        pos, exciter, n, a, b = state
        m = n + (2*pos-1)*shifts[exciter]
        return (1-pos, exciter, m, a, b) if 0 <= m <= bound else state

    def contact(state, at):
        pos, exciter, n, a, b = state
        cost = (shifts[1]-shifts[0])*pos
        m = n + (2*exciter-1)*cost
        if at != pos or not 0 <= m <= bound:
            return state
        return (pos, 1-exciter, m, b, a)

    up = lambda s: contact(s, 1)
    down = lambda s: contact(s, 0)
    worst = 0.
    # Exact integer permutations, including inadmissible endpoints, in the whole registered sector.
    for p,i,n in itertools.product(range(2),range(2),range(bound+1)):
        for colours in [(0,1),(2,0)]:
            s = (p,i,n,*colours)
            for operation in [lift, up, down]:
                image = operation(s)
                assert operation(image) == s
                worst = max(worst, abs(total(image)-total(s)))
    assert worst < 1e-12
    visited = []
    for reverse in [False,True]:
        path = [down,lift,up,lift] if reverse else [lift,up,lift,down]
        for a,b in itertools.product(range(3),repeat=2):
            start = (0,0,first,a,b)
            state = start
            balances = [first]
            for operation in path:
                state = operation(state)
                balances.append(state[2])
            assert state == start
        visited.append(balances)
    # On the complete one-excitation travelling pair a common upper excitation shift
    # plus the opposite upper ground baseline changes no physical energies on that sector.
    chi = 3*step
    for level in range(2):
        proper_gap = (state_energy[1,level] - base*step)/lapse
        assert abs((base*step-chi)+lapse*(proper_gap+chi/lapse)-state_energy[1,level]) < 1e-12
    return {"forward_bank_indices":visited[0],"reverse_bank_indices":visited[1],
            "exchange_and_lifts_return_all_nine_colour_basis_vectors":True,
            "bounded_bank_unitaries_conserve_complete_Killing_energy":True,
            "equal_single_excitation_competitor_upper_local_gap_shift":chi/lapse}


def rabi(detuning, g, clock):
    om=math.hypot(g,detuning/2)
    return (g/om*math.sin(om*clock))**2


def rounded(value):
    if isinstance(value, dict):
        return {k:rounded(v) for k,v in value.items()}
    if isinstance(value,list):
        return [rounded(v) for v in value]
    if isinstance(value,(float,np.floating)):
        return round(float(value),12)
    return value


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    static = json.loads((HERE/cfg["static_clock_and_source"]).read_bytes())["static"]
    trials = json.loads((HERE/cfg["original_material_heat_receipt"]).read_bytes())["material_trials"]
    moving = json.loads((HERE/cfg["registered_low_carrier_mass_example"]).read_bytes())
    base_energy = moving["complete_carrier_low_rest_energy_benchmark_in_KG"] + cfg["second_ground_carrier_energy"]
    initial = next(x["either_nonzero_heat"] for x in trials if x["theta_over_pi"]==.25
                   and x["model"]=="whole_carrier")
    gap,K = static["one_grid_energy_KG"],static["K"]
    step = (K-1)*gap*cfg["bank_step_over_original_gap_times_lapse_difference"]
    b_lo = cfg["excited_minus_ground_lift_in_bank_quanta"]
    lifts = step*np.array(b_lo)
    bottom = np.array([gap,gap])
    upper_ref = gap
    topB = upper_ref+(bottom[1]-bottom[0]+lifts[1]-lifts[0])/K
    top = np.array([gap,topB])
    expect(K*top-bottom,lifts)
    S1=np.array([[-1,1]])
    S2=np.array([[-1,1],[-2,1]])
    assert np.linalg.matrix_rank(S1)==1 and np.linalg.matrix_rank(S2)==2
    shared = np.ones(2)
    expect(S1@shared,0)
    expect(S2@shared,[0,-1])
    # Check a real optional work/lift scalar on 2A -> B against the ordinary one.
    spans = S2@lifts
    expect(spans,[step,-3*step])
    estimate_err = cfg["training_absolute_error_low_gap_difference"]+2*cfg["training_absolute_error_each_differential_lift"]
    kerr = cfg["clock_ratio_absolute_error"]
    local_diff_bounds = [(step-estimate_err)/(K+kerr),(step+estimate_err)/(K-kerr)]
    meter = cfg["independent_absolute_error_local_reference_A_and_B_test_each"]
    inferred = [gap-meter+local_diff_bounds[0],gap+meter+local_diff_bounds[1]]
    g = cfg["top_exchange_element_in_bank_quanta"]*step
    time=math.pi/(2*g)
    trial_error=estimate_err+cfg["held_out_bank_step_absolute_error"]
    omega_ratio=math.hypot(1,trial_error/(2*g))
    assert omega_ratio < 2
    paid_floor = (math.sin(math.pi*omega_ratio/2)/omega_ratio)**2
    unpaid_ceiling = 1/(1+((step-estimate_err)/(2*g))**2)
    return rounded({"K":K,"low_gap":gap,"common_work_quantum":step,
       "differential_lifts_A_B":lifts.tolist(),"held_out_upper_B_proper_gap":topB,
       "upper_B_minus_A_proper_gap":topB-gap,"predicted_interval_upper_B_with_training_errors":inferred,
       "predicted_upper_B_minus_A_interval":local_diff_bounds,
       "history":exact_store_cycle(cfg,step,gap,K,base_energy),
       "optional_new_port_upper_release_minus_lower_release_common_units":-spans[1],
       "new_reaction_nullities":[1,0],"actual_top_contact": {
         "g_common_energy":g,"pulse_duration_hbar_per_common_energy":time,
         "duration_in_outer_proper_time_units":K*time,
         "zero_feed_central_probability":rabi(step,g,time),
         "mean_switch_work_without_discrete_feed_at_central_detuning":step*rabi(step,g,time),
         "one_step_feed_central_probability":rabi(0,g,time),
         "zero_feed_any_time_ceiling_with_training_errors":unpaid_ceiling,
         "one_step_at_fixed_time_floor_with_training_and_bank_errors":paid_floor,
         "joint_paid_floor_per_old_ready_times_B_and_mechanism_readiness":initial*paid_floor,
         "joint_unpaid_ceiling_per_old_ready_times_B_and_mechanism_readiness":initial*unpaid_ceiling}})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    verify=parser.parse_args().check
    result=calculate()
    target=HERE/"results.json"
    if verify:
        if result != json.loads(target.read_bytes()):
            raise SystemExit("1894 recorded result mismatch")
        print("1894 main",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
