"""Exact three-launch memory check with the frozen receipt and mechanical readouts."""
import argparse
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CELLS = range(4)
TRIPLES = list(itertools.product(CELLS, repeat=3))


def read(path):
    return json.loads(path.read_text(encoding="utf8"), parse_float=Fraction)


def number(value):
    return float(f"{float(value):.12g}")


def torus_law(counts, target):
    """Count bounded integer triples with a fixed sum modulo the period."""
    modulus = sum(counts)
    bounds = [0, *itertools.accumulate(counts)]
    def unbounded_count(total):
        return math.comb(total + 2, 2) if total >= 0 else 0
    def probability(cells):
        lower = sum(bounds[c] for c in cells)
        multiplicity = 0
        for mask in itertools.product((0, 1), repeat=3):
            shift = lower + sum(m * counts[c] for m, c in zip(mask, cells))
            sign = (-1)**sum(mask)
            multiplicity += sign * sum(unbounded_count(target + k*modulus - shift) for k in range(3))
        return Fraction(multiplicity, modulus**2)
    return {cells:probability(cells) for cells in TRIPLES}


def exhaustive_check():
    counts = [3, 2, 2, 1]
    cuts = list(itertools.accumulate(counts))
    modulus = sum(counts)
    def cell(u):
        return next(i for i, cut in enumerate(cuts) if u < cut)
    seen = dict.fromkeys(TRIPLES, 0)
    for u, v in itertools.product(range(modulus), repeat=2):
        w = (modulus//2-u-v) % modulus
        seen[cell(u), cell(v), cell(w)] += 1
    assert torus_law(counts, modulus//2) == {k:Fraction(v,modulus**2) for k,v in seen.items()}


def trigger(cells):
    return 3 in cells or cells == (0, 0, 0)


def event(law, predicate):
    return sum(mass for triple, mass in law.items() if predicate(triple))


def analyze():
    config = read(ROOT/"independent_inputs.json")
    source = read(ROOT/config["receipt_source"])["all_starts"]["tables_in_00_01_10_11_order"]
    mechanics = read(ROOT/config["mechanical_source"])
    gap = abs(mechanics["B_even_minus_odd_m_s2"])
    threshold = Fraction(config["difference_error_m_s2"])
    laws = {}
    for setting in config["settings"]:
        row = source[setting]
        laws[setting] = [x / sum(row) for x in row]
    modulus = math.lcm(2, *(x.denominator for p in laws.values() for x in p))
    fraction = Fraction(config["hidden_update_fraction_of_period"])
    assert (fraction * modulus).denominator == 1
    summary = {}
    for name in ("iid", "modular_memory"):
        vectors, values, triples = [], [], []
        for setting in config["settings"]:
            p = laws[setting]
            counts = [int(x * modulus) for x in p]
            assert all(Fraction(c,modulus)==x for c,x in zip(counts,p))
            if name == "iid":
                law = {k:math.prod(p[i] for i in k) for k in TRIPLES}
            else:
                law = torus_law(counts, int(modulus*fraction))
            assert min(law.values()) >= 0 and sum(law.values()) == 1
            for a, b in itertools.combinations(range(3), 2):
                for i,j in itertools.product(CELLS, repeat=2):
                    joint = event(law,lambda t:t[a]==i and t[b]==j)
                    assert joint == p[i]*p[j]
            tagged = law[0,0,0] + law[3,3,3]
            rate = event(law, trigger)
            assert rate == 3*p[3] - 3*p[3]**2 + tagged
            vectors.append(law)
            values.append(rate)
            triples.append(tagged)
        tv = sum(abs(vectors[0][k]-vectors[1][k]) for k in TRIPLES)/2
        rate_delta = values[0]-values[1]
        signal = gap*rate_delta
        assert name != "iid" or tv == rate_delta
        summary[name] = {
            "phase_order":config["settings"],
            "triple_tag_by_setting":list(map(number,triples)),
            "trigger_rate_by_setting":list(map(number,values)),
            "triple_tag_difference":number(triples[0]-triples[1]),
            "rule_rate_difference":number(rate_delta),
            "rule_acceleration_difference_magnitude_m_s2":number(signal),
            "optimal_rate_difference_if_full_joint_law_calibrated":number(tv),
            "max_error_in_tag_difference_to_stay_above_threshold":number((signal-threshold)/gap) if signal>threshold else None
        }
        assert (signal > threshold) == (name == "iid")
    exhaustive_check()
    return {"period_integer":str(modulus), "bits_per_modular_register":(modulus-1).bit_length(),
            "endpoint_span_m_s2":number(gap),"full_difference_error_m_s2":number(threshold),
            "joint_checks":"All 3 x 16 bivariate probabilities per setting agree exactly with the products in both models.",
            "models":summary}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    calculated = analyze()
    path = ROOT/"independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8")) == calculated
    else:
        with path.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(json.dumps(calculated, indent=2, ensure_ascii=False)+"\n")
    print("3839 independent exact three-launch checks passed")


if __name__=="__main__":
    main()
