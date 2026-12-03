"""Exact finite exchange statistics and independent coarse-readout entropies."""
import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import product
import json
import math
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
INPUT = json.loads((FOLDER / "inputs.json").read_text(encoding="utf-8"))


def one_contact(ratio, exchange):
    hot_odds = Fraction(INPUT["hot_excitation_odds"])
    cold_odds = hot_odds / ratio
    hot = hot_odds / (1 + hot_odds)
    cold = cold_odds / (1 + cold_odds)
    gain = exchange * hot * (1 - cold)
    loss = exchange * cold * (1 - hot)
    # Also calculate from the energy-basis transition table, including equal occupancies.
    from_states = defaultdict(Fraction)
    for a, b in product((0, 1), repeat=2):
        probability = (hot if a else 1-hot) * (cold if b else 1-cold)
        from_states[0] += probability * (1-exchange)
        from_states[a-b] += probability * exchange
    assert from_states == {1: gain, -1: loss, 0: 1-gain-loss}
    return from_states


def aggregate(distribution, weights):
    out = defaultdict(Fraction)
    for charges, prob in distribution.items():
        heat = sum(charges)
        moment = sum(c*w for c, w in zip(charges, weights))
        out[heat, moment] += prob
    return out


def relative_entropy_with_sign_reversal(distribution):
    return sum(float(p) * math.log(float(p / distribution[tuple(-c for c in path)]))
               for path, p in distribution.items())


def stats(ratios, rates, weights):
    edges = [one_contact(r, t) for r, t in zip(ratios, rates)]
    paths = {path: math.prod(edge[q] for q, edge in zip(path, edges))
             for path in product((-1, 0, 1), repeat=len(edges))}
    assert sum(paths.values()) == 1
    measured = aggregate(paths, weights)
    means = [edge[1] - edge[-1] for edge in edges]
    full = relative_entropy_with_sign_reversal(paths)
    reduced = relative_entropy_with_sign_reversal(measured)
    mean_thermo = sum(float(m)*math.log(r) for m,r in zip(means,ratios))
    assert abs(full - mean_thermo) < 1e-14
    ratios_by_readout = defaultdict(set)
    for path, prob in paths.items():
        Q = sum(path)
        M = sum(c*w for c,w in zip(path,weights))
        rev = tuple(-c for c in path)
        odds = prob / paths[rev]
        assert odds == math.prod(Fraction(r)**c for r,c in zip(ratios,path))
        ratios_by_readout[Q, M].add(odds)
    assert sum(measured.values()) == 1
    out = {
        "individual_currents": list(map(str,means)),
        "mean_net_heat": str(sum(means)),
        "mean_moment": str(sum(w*m for w,m in zip(weights,means))),
        "log_ratio_full_nats": round(full, 10),
        "log_ratio_two_registers_nats": round(reduced, 10),
        "discarded_mean_nats": round(full-reduced, 10),
        "reversal_odds_at_Q0_Mminus1": str(measured[0,-1]/measured[0,1]),
        "fine_odds_at_Q0_Mminus1": sorted(map(str,ratios_by_readout[0,-1])),
        "number_of_colliding_readouts_with_unequal_odds":
            sum(len(s)>1 for s in ratios_by_readout.values())
    }
    return out, ratios_by_readout


def predict():
    weights = INPUT["weights"]
    old = INPUT["affine_forward_backward_odds"]
    new = INPUT["bent_forward_backward_odds"]
    rates = [Fraction(t) for t in INPUT["exchange_probabilities"]]
    affine, groups = stats(old,rates,weights)
    for (heat, moment), path_ratios in groups.items():
        assert path_ratios == {Fraction(2)**(heat+moment)}
    assert affine["discarded_mean_nats"] == 0
    # Calibrate the second channel's third contact to the same ordinary current
    # using only its own occupation and exchange populations.
    def current(r):
        p = one_contact(r,Fraction(1))
        return p[1]-p[-1]
    matched_rate = rates[-1]*current(old[-1])/current(new[-1])
    assert 0 < matched_rate < 1
    bent,_ = stats(new,rates[:-1]+[matched_rate],weights)
    assert affine["individual_currents"] == bent["individual_currents"]
    assert affine["mean_moment"] == bent["mean_moment"]
    assert bent["discarded_mean_nats"] > 0
    assert bent["fine_odds_at_Q0_Mminus1"] == ["1/2", "1/4"]
    return {"affine_profile":affine,"nonaffine_same_currents":bent,
            "third_contact_matched_exchange_probability":str(matched_rate),
            "resolution_in_moment_units_for_integer_decoding":"strictly below 1/2"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    checking = parser.parse_args().check
    result = predict()
    target = FOLDER/"results.json"
    if checking:
        assert result == json.loads(target.read_text(encoding="utf-8"))
    else:
        target.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    import hashlib
    print("PASS",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
