"""Parity-projected BCS island and a lead-resolved hidden-current test."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def parity_ratio_bounds(gap, thermal, dos_volume):
    # Log-products in the even/odd BCS projection; DOS is two-spin normal DOS.
    # Positive and monotone in kinetic energy measured from the Fermi surface.
    maximum = gap+60*thermal
    steps = 65536
    width = maximum/steps
    def f(x):
        return math.atanh(math.exp(-math.hypot(gap,x)/thermal))
    lower = width*math.fsum(f(i*width) for i in range(1,steps+1))
    residual = thermal*math.exp(-maximum/thermal) / (1-math.exp(-2*gap/thermal))
    upper = lower + width*(f(0)-f(maximum)) + residual
    return [math.tanh(2*dos_volume*x) for x in (lower,upper)]


def odd_chance(gate, ec_kT, parity_ratio):
    weights = [math.exp(-ec_kT*(n-gate)**2) for n in range(-8,9)]
    even = math.fsum(weights[::2])
    odd = parity_ratio*math.fsum(weights[1::2])
    return odd/(even+odd)


def equal_gate(ec_kT, ratio):
    left, right = .5, 1.
    for _ in range(54):
        middle = .5*(left+right)
        if odd_chance(middle,ec_kT,ratio) < .5:
            left = middle
        else:
            right = middle
    return (left+right)/2


def calculate(d):
    e, k = d["electron_charge_C"], d["boltzmann_J_K"]
    ec, gap = d["Ec_ueV"]*1e-6*e, d["gap_ueV"]*1e-6*e
    volume = math.prod(d["dimensions_nm"])*1e-27
    dos_vol = d["dos_per_J_per_m3"]*volume
    rows = []
    for temperature in [d["paper_bath_K"],d["proposed_second_equilibrium_temperature_K"]]:
        thermal = k*temperature
        bounds = parity_ratio_bounds(gap,thermal,dos_vol)
        pred = [equal_gate(ec/thermal,r) for r in reversed(bounds)]
        rows.append({
            "T_K": temperature,
            "BCS_odd_even_partition_ratio": bounds,
            "BCS_parity_free_energy_ueV": [-thermal*math.log(r)/e*1e6 for r in reversed(bounds)],
            "even_odd_crossover_gate_e": pred,
            "odd_probability_at_zero_gate": [odd_chance(0.,ec/thermal,r) for r in bounds],
            "odd_probability_at_odd_integer_gate": [odd_chance(1.,ec/thermal,r) for r in bounds],
            "odd_probability_at_extra_gate": [odd_chance(d["additional_gate_test_e"],ec/thermal,r) for r in bounds]
        })
        assert pred[1]-pred[0] < 1.e-5
    w = d["R2_kohm"]/(d["R1_kohm"]+d["R2_kohm"])
    shift, gamma = d["hidden_directional_fraction_shift"], d["illustrative_parity_aggregate_rate_each_way_Hz"]
    plus, minus = w+shift, w-shift
    assert 0 < minus < w < plus < 1
    assert math.isclose((minus+plus)*gamma/2,w*gamma)
    affinity = math.log((plus*(1-minus))/(minus*(1-plus)))
    net = gamma*shift
    bias = d["admitted_label_probability_bias"]
    samples = d["resolved_counts_per_parity_direction"]
    qp = d["subgap_qp_fit_Hz"]
    rec = d["test_pair_recombination_published_Hz"]
    excitation_bound = d["breaking_rate_quiescent_bound_Hz"]
    return {
        "thermal_zero_bias_predictions":rows,
        "unprojected_entropyless_charge_crossing_e": .5*(1+gap/ec),
        "thermal_gate_shift_60_to_100mK_min_max_e":
            [rows[0]["even_odd_crossover_gate_e"][i]-rows[1]["even_odd_crossover_gate_e"][1-i]
             for i in range(2)],
        "two_reservoir_counterexample": {
            "common_stationary_odd_probability":.5,"common_even_and_odd_mean_dwell_us":1e6/gamma,
            "null_left_fraction_both_directions":w,
            "driven_left_fractions_by_direction":[plus,minus],
            "common_unsigned_left_rate_Hz":w*gamma,
            "driven_net_left_electrons_per_s":net,"driven_net_left_fA":net*e*1e15,
            "driven_cycle_affinity_nats":affinity,
            "work_per_cycle_ueV_at_60mK":affinity*k*d["paper_bath_K"]/e*1e6,
            "ideal_dissipation_aW_at_60mK":affinity*k*d["paper_bath_K"]*net*1e18,
            "two_hypothesis_sum_of_wrong_decision_probability_bounds":
               2*math.exp(-samples*(shift-2*bias)**2),
            "mean_seconds_for_two_times_registered_sample_count":2*samples/gamma
        },
        "published_same_sample_rate_model": {
            "amplification_electrons_per_broken_pair_low_breaking_limit":4*qp/rec,
            "mean_electrons_per_second_at_breaking_upper_bound":4*qp*excitation_bound/(rec+excitation_bound),
            "current_at_breaking_upper_bound_fA":4*qp*excitation_bound/(rec+excitation_bound)*e*1e15,
            "threshold_pair_energy_times_rate_aW":2*gap*excitation_bound*1e18
        }
    }


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return float(format(x,".11g")) if isinstance(x,float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    d = json.loads((ROOT/"independent_inputs.json").read_text(encoding="utf-8"))
    value = rounded(calculate(d))
    filename = ROOT/"independent_results.json"
    if args.check:
        assert value == json.loads(filename.read_text(encoding="utf-8"))
        print("3770: parity partition bounds, signed-lead counterexample and final publication checked.")
    else:
        with filename.open("x",encoding="utf-8") as f:
            f.write(json.dumps(value,indent=2,allow_nan=False)+"\n")
