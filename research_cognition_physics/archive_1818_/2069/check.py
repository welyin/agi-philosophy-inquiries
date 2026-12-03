"""Converse for sending a measured net heat count on a specified null-cut channel."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def entropy(probabilities):
    return -math.fsum(p * math.log(p) for p in probabilities if p > 0)


def probability_law(weights, blocks):
    # Keep the convolution exact before evaluating its entropy.
    law = [1]
    for _ in range(blocks):
        updated = [0] * (len(law) + 2)
        for offset, total in enumerate(law):
            for jump, weight in enumerate(weights):
                updated[offset + jump] += total * weight
        law = updated
    return [n / sum(law) for n in law]


def bounds(count, error, prior_entropy):
    conditional_entropy = entropy([error,1-error]) + error*math.log(count-1)
    fano = max(0, prior_entropy - conditional_entropy)
    uniform_fano = math.log(count) - conditional_entropy
    pair = (count-1)/(2*count)*(1-2*error)*(math.log1p(-error)-math.log(error))
    return dict(actual_prior_fano=fano,uniform_test_fano=uniform_fano,
                pair_converse_for_worst_case=pair,
                minimum_uniform_test_budget=max(uniform_fano,pair))


def calculate():
    config = json.loads((ROOT/"inputs.json").read_bytes())
    source = json.loads((ROOT/config["material_source"]).read_bytes())
    raw = [Fraction(source["one_block_weight_before_recoil"][str(c)]) for c in (-1,0,1)]
    weights = [w/sum(raw) for w in raw]
    common_den = math.lcm(*(w.denominator for w in weights))
    block_count = config["blocks"]
    p = probability_law([int(w*common_den) for w in weights], block_count)
    count = len(p)
    assert count == 2*block_count+1 and p==p[::-1] and min(p)>0
    assert abs(sum(p)-1)<1e-14
    variance = math.fsum((i-block_count)**2*pr for i,pr in enumerate(p))
    assert abs(variance - block_count*float(weights[0]+weights[2])) < 1e-12
    costs={str(e): bounds(count,e,entropy(p)) for e in config["error_rates"]}
    verify = config["example"]
    assert max(verify["cuts"]) < min(verify["pulse_support"])
    moments = [verify["twopi_times_excess_null_energy_in_calibrated_units"]*
               (verify["centroid"]-cut) for cut in verify["cuts"]]
    required = costs["0.01"]["minimum_uniform_test_budget"]
    assert moments[0] > required > moments[1] > costs["0.01"]["actual_prior_fano"]
    return dict(one_block_probability=[str(w) for w in weights],possible_heat_counts=count,
                true_entropy_64_nats=entropy(p),true_variance_64=variance,
                uniform_test_entropy_nats=math.log(count),bound_in_nats=costs,
                equal_energy_code_modular_budget_at_each_cut=moments)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    path=ROOT/"results.json"
    if args.check:
        assert json.loads(path.read_bytes()) == result
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
