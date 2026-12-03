"""Population tests for a single uniformly located finite material tape."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
warm, cold = (4, 2, 1), (1024, 32, 1)
words = list(product(range(3), repeat=4))
den = sum(warm)**2 * sum(cold)**2
weights = [warm[a]*cold[b]*cold[c]*warm[d] for a,b,c,d in words]
assert sum(weights) == den and min(weights) == 1


def max_support_mass(k, slots):
    # At fixed total exponent all individual words have the same mass.
    classes = {0: 1}
    exponents = [a+5*b+5*c+d for a,b,c,d in words]
    for _ in range(k):
        expanded = {}
        for energy, multiplicity in classes.items():
            for shift in exponents:
                expanded[energy+shift] = expanded.get(energy+shift, 0) + multiplicity
        classes = expanded
    assert sum(classes.values()) == 81**k
    picked = 0
    total = Fraction(0)
    for energy, multiplicity in sorted(classes.items()):
        n = min(slots-picked, multiplicity)
        total += n * Fraction(max(weights), den)**k / 2**energy
        picked += n
        if picked == slots:
            break
    return total


def best_single_uniform(slots):
    ideal = [Fraction(slots*w, den) for w in weights]
    counts = [int(x) for x in ideal]
    order = sorted(range(len(ideal)), key=lambda j: ideal[j]-counts[j], reverse=True)
    for j in order[:slots-sum(counts)]:
        counts[j] += 1
    assert sum(counts) == slots
    tv = sum(abs(Fraction(n,slots) - Fraction(w,den))
             for n,w in zip(counts,weights))/2
    return float(tv)


def check_cycle():
    # Euler cycle of the order-two digraph, with three equiprobable labels.
    edges = {a: list(range(3)) for a in range(3)}
    stack, reverse_path = [0], []
    while stack:
        a = stack[-1]
        if edges[a]:
            stack.append(edges[a].pop())
        else:
            reverse_path.append(stack.pop())
    cycle = reverse_path[::-1][:-1]
    assert len(cycle) == 9
    pairs = [(cycle[i], cycle[(i+1) % 9]) for i in range(9)]
    assert len(set(pairs)) == 9
    bits = [int(a == 2) for a in cycle]
    histogram = [sum((bits[i], bits[(i+1)%9]) == b for i in range(9))
                 for b in product(range(2),repeat=2)]
    assert histogram == [4,2,2,1]
    return histogram


def evidence():
    slots = 1057
    assert math.gcd(min(weights),den)==1
    return {
        "uniform_phase_period_single_min": den,
        "uniform_phase_period_two_adjacent_min": den**2,
        "all_highest_occupation_probability": str(Fraction(1,den)),
        "best_single_block_unrestricted_TV_1057": round(best_single_uniform(slots),10),
        "unrestricted_support_TV_lower_1057": {
            str(k): round(float(1-max_support_mass(k, slots)),10)
            for k in [1,2,4,8,16]},
        "coarse_grained_toy_adjacent_histogram": check_cycle(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = HERE/"independent_results.json"
    result = evidence()
    data = json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == result
        print("2521 independent", hashlib.sha256(data.encode()).hexdigest()[:12])
    else:
        target.write_bytes(data.encode("utf-8"))
