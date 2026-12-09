"""Finite three-port charge statistics, entropy and phase-reversal holdout."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def product_distribution(transmissions):
    coefficients = [Fraction(1)]
    for p in transmissions:
        coefficients = [(1-p)*a+p*b for a,b in
                        zip(coefficients+[Fraction(0)], [Fraction(0)]+coefficients)]
    return coefficients


def entropy(weights):
    return -sum(float(p)*math.log(float(p)) for p in weights if p)


def assess(config, numerator):
    rates = [Fraction(x, config["denominator"]) for x in numerator]
    dist = product_distribution(rates)
    mean = sum(rates)
    variance = sum(p*(1-p) for p in rates)
    mode_entropy = sum(entropy([p,1-p]) for p in rates)
    parity = sum((-1)**k * x for k,x in enumerate(dist))
    # Formula using only a forward scalar count and no eigenvalue inversion.
    coherent = float(parity**2)
    incoherent = float(math.prod(p*p+(1-p)**2 for p in rates))
    # A resolvable count interval bounds parity and its squared modulus continuously even near a repeated root.
    statistical = math.sqrt(math.log(2*config["simultaneous_estimates"]/config["family_failure"])
                            / (2*config["shots_per_setting"]))
    first_error = statistical + config["charge_event_bias"] + config["independent_preparation_trace_distance"]
    first_error += len(rates) * config["per_splitter_angle_error"]
    magnitude = abs(float(parity))
    inferred = [max(0., magnitude-2*first_error)**2, min(1., magnitude+2*first_error)**2]
    echo_err = statistical + config["charge_event_bias"] + config["independent_preparation_trace_distance"]
    echo_err += config["return_extra_bias"] + 2*len(rates)*config["per_splitter_angle_error"]
    echo_err += len(rates)*config["return_phase_error"]
    # Cubic recovered from factorial moments, with exact rational checks including degenerate eigenvalues.
    factorials = [sum(math.comb(k,r)*dist[k] for k in range(r,len(dist))) for r in range(len(dist))]
    for p in rates:
        assert sum((-1)**i*e*p**(len(rates)-i) for i,e in enumerate(factorials)) == 0
    return {"mean":float(mean), "variance":float(variance), "count_probabilities":list(map(float,dist)),
            "triplet_probability":float(dist[3]), "right_mean_received_energy":float(mean)*config["carrier_energy_over_reference"],
            "orbital_entropy_nats":mode_entropy, "number_sector_entropy_nats":entropy(dist),
            "within_sector_entanglement_nats":mode_entropy-entropy(dist), "parity":float(parity),
            "return_probability_pi":coherent, "logged_return_probability_any_phase":incoherent,
            "return_inferred_from_parity_band":inferred, "return_readout_halfwidth":echo_err,
            "triple_count_halfwidth":first_error,
            "return_band_including_two_measurements":[max(0.,inferred[0]-echo_err), min(1.,inferred[1]+echo_err)],
            "characteristic_factorial_moments":list(map(float,factorials))}


def close(expected, actual):
    if isinstance(expected,dict):
        return expected.keys()==actual.keys() and all(close(v,actual[k]) for k,v in expected.items())
    if isinstance(expected,list):
        return len(actual)==len(expected) and all(close(x,y) for x,y in zip(expected,actual))
    return math.isclose(expected,actual,abs_tol=2e-12,rel_tol=2e-11)


def main():
    parser = argparse.ArgumentParser()
    opt = parser.add_mutually_exclusive_group(required=True)
    opt.add_argument("--write",action="store_true")
    opt.add_argument("--check",action="store_true")
    args = parser.parse_args()
    cfg = json.loads((BASE/"inputs.json").read_text(encoding="utf8"))
    assert cfg["echo_holdout_phase_over_pi"]==1
    values = {name:assess(cfg, vector) for name,vector in cfg["contacts"].items()}
    a,b = values["A"],values["B"]
    assert (a["mean"],a["variance"])==(b["mean"],b["variance"])
    assert a["triplet_probability"]+2*a["triple_count_halfwidth"]<b["triplet_probability"]
    assert a["return_band_including_two_measurements"][1]<b["return_band_including_two_measurements"][0]
    assert min(a["logged_return_probability_any_phase"],b["logged_return_probability_any_phase"])>0.23
    path = BASE/"results.json"
    if args.write:
        path.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
    else:
        assert close(values,json.loads(path.read_bytes()))
        print("2962 exact factorial moments, entropy and echo holdout checked.")


if __name__=="__main__":
    main()
