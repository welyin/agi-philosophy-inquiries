"""Two finite, isospectral internal energy materials with distinguishable first echoes."""
import argparse
import hashlib
import itertools
import json
from fractions import Fraction as F
from pathlib import Path


LEVELS = range(4)
V = (-1, 3, -3, 1)
PERMUTATIONS = tuple(itertools.permutations(LEVELS))


def integer_table(contrast):
    return [[9+contrast*V[j]*V[i] for i in LEVELS] for j in LEVELS]


def material_layers(table):
    """Use each permutation layer as four energy eigenstates of one sector."""
    counts = [list(row) for row in table]
    records = []
    for _ in range(36):
        permutation = next(p for p in PERMUTATIONS if all(counts[p[i]][i] for i in LEVELS))
        records.append(permutation)
        for i in LEVELS:
            counts[permutation[i]][i] -= 1
    assert not any(any(row) for row in counts)
    return records


def work_probabilities(layers, probabilities, reverse):
    histogram = {difference: F(0) for difference in range(-3,4)}
    for layer in layers:
        assert sorted(layer) == list(LEVELS)
        for start, finish in enumerate(layer):
            if reverse:
                amount, weight = start-finish, probabilities[finish]
            else:
                amount, weight = finish-start, probabilities[start]
            histogram[amount] += weight/len(layers)
    assert sum(histogram.values()) == 1
    return histogram


def moment(hist, power):
    return sum(weight * amount**power for amount, weight in hist.items())


def run():
    for power in (0, 1, 2):
        assert sum(V[j]*j**power for j in LEVELS) == 0
    materials = [material_layers(integer_table(contrast)) for contrast in (0,1)]
    # Monoenergetic preparations include all canonical mixtures of each sector.
    for initial in LEVELS:
        p = [F(i==initial) for i in LEVELS]
        for reverse in (False, True):
            hist = [work_probabilities(layers,p,reverse) for layers in materials]
            for power in (0,1,2):
                assert moment(hist[0], power) == moment(hist[1], power)
    beta_weights = [F(x,15) for x in (8,4,2,1)]
    histogram = [work_probabilities(layers,beta_weights,False) for layers in materials]
    odd = [sum(weight for w,weight in hist.items() if w%2) for hist in histogram]
    visibility = [1-2*p for p in odd]
    assert odd == [F(1,2),F(3,10)] and visibility == [0,F(2,5)]
    third_difference = moment(histogram[1],3)-moment(histogram[0],3)
    assert third_difference == -F(1,90)
    # In this sudden switch any oscillator work is a constant plus k * 2Δ.
    # Its parity therefore drops out at the first mechanical recurrence.
    return {
        "round":2469, "levels_in_units_of_delta":list(LEVELS), "degeneracy_per_level":36,
        "raw_layer_multiplicities_hidden_sector":[
            [{"permutation":list(p),"copies":layers.count(p)} for p in PERMUTATIONS if p in layers]
            for layers in materials],
        "beta_delta":"ln 2", "delta_over_hbar_omega":"1/2",
        "sudden_switch_hidden_work_moments_in_powers_of_gap":[
            [str(moment(hist,power)) for power in (1,2,3)] for hist in histogram],
        "hidden_work_distributions_in_order_minus3_to_plus3":[
            [str(hist[w]) for w in range(-3,4)] for hist in histogram],
        "odd_probabilities":[str(p) for p in odd],
        "signed_echo_after_removing_common_phase":[str(x) for x in visibility],
        "phase_corrected_Bell_return_over_all_trials":[str((1+abs(z))/2) for z in visibility],
        "hidden_third_work_moment_difference_in_gap_cubed":str(third_difference),
        "registered_references":"unit visibility for the free mechanical full cycle; no public charge copy"
    }


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = run()
    raw = (json.dumps(result, indent=2)+"\n").encode()
    out = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert json.loads(out.read_text(encoding="utf-8")) == result
    else:
        out.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
