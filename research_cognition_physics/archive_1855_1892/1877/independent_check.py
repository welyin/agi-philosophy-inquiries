"""Local reversible eligibility test on the hyperplane stocks of rounds 1876/77."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent


def bit(normal, value, intercept):
    return ((normal & value).bit_count() % 2) ^ intercept


def evaluations(m):
    return {(normal, b): sum(bit(normal, i, b) << (i-1) for i in range(1, 2**m))
            for normal in range(2**m) for b in range(2)}


def constrained_masks(words, holes):
    """Certified trace of an actual K-1 pattern when the proposed site is empty."""
    accepted = {}
    for (_, b), word in words.items():
        ones = [i for i in range(15) if (word >> i) & 1]
        for j in range(holes-b+1):
            for positions in combinations(ones, j):
                y = word ^ sum(1 << k for k in positions)
                assert y not in accepted
                accepted[y] = b
    return accepted


def full_stock_pass(accepted, k):
    counts = [0, 0]
    for y, b in accepted.items():
        counts[b] += math.comb(112, k-y.bit_count())
    denominator = math.comb(127, k)
    return [F(v, denominator) for v in counts]


def triple_error(t):
    return F(3*t,127)-F(2*math.comb(t,2),2667)


def actual_triples(holes, x):
    # Test every unordered affine 2-flat containing the proposed address.
    bank = set(range(64)) - holes
    true = x < 64
    bad = total = 0
    for u in range(1, 128):
        for v in range(u+1, 128):
            if (u ^ v) <= v:
                continue
            ans = sum((x ^ z) in bank for z in (u,v,u ^ v)) % 2
            bad += (ans != true)
            total += 1
    assert total == 2667
    frac = F(bad,total)
    assert frac == triple_error(len(holes - {x}))
    return frac


def same_seven(holes):
    flat, full = set(range(8)), set(range(128))
    planes = [{i for i in full if bit(1,i,1)}, {i for i in full if bit(2,i,0)}]
    pair, cut = [], set.intersection(*planes)
    for h in planes:
        lost = h & (flat-cut)
        for extra in sorted(h-flat)[:holes-len(lost)]:
            lost.add(extra)
        pair.append(h-lost)
    a, b = pair
    assert len(a)==len(b)==64-holes and (a & flat)==(b & flat) and 0 not in (a|b)
    assert 0 in planes[0] and 0 not in planes[1]
    return sorted(a & flat)


def on_promise_gate(words, holes):
    # Predicted direction unchanged with the actual tested slot empty or filled.
    for (_, b), word in words.items():
        ones = [i for i in range(15) if (word >> i) & 1]
        for changed in combinations(ones, min(holes, len(ones))):
            y = word ^ sum(1 << k for k in changed)
            choices = [k[1] for k, w in words.items() if (y^w).bit_count() <= 3]
            assert choices == [b]


def cheapest_fixed_subset(words, holes):
    # Two opposite intercepts can cast the same lower weight shadow iff both
    # sets of discrepant 1s fit their respective missed-site budgets.
    opposite = {(u & ~v, v & ~u) for (_, plus), u in words.items() if plus
                for (_, minus), v in words.items() if not minus}
    counts = [0]*16
    witness = None
    for mask in sorted(range(1 << 15), key=int.bit_count):
        if all((a & mask).bit_count() >= holes or (b & mask).bit_count() > holes
               for a, b in opposite):
            counts[mask.bit_count()] += 1
            if witness is None:
                witness = mask
    return {"minimum": witness.bit_count(),
            "example_nonzero_offsets": [i+1 for i in range(15) if (witness>>i)&1],
            "valid_subsets_per_size_0_through_15": counts,
            "distinct_one_sided_difference_pairs": len(opposite)}


def calculate():
    config = json.loads((HERE.parent/"1876"/"inputs.json").read_text(encoding="utf-8"))
    assert config["dimension"] == 7
    words = evaluations(4)
    dmin = min((u^v).bit_count() for u,v in combinations(words.values(), 2))
    assert dmin == 7
    rows = []
    for K in (63,62):
        k = K-1
        holes = 64-k
        accepted = constrained_masks(words,holes)
        full_yes = full_stock_pass(accepted,k)
        elig = F(holes,128-k)
        misses = actual_triples(set(range(holes)),0)
        false_yes = actual_triples(set(range(holes)),127)
        trial = elig*(1-misses)+(1-elig)*false_yes
        seven = same_seven(holes)
        on_promise_gate(words,holes)
        rows.append({"initial_paid_count": K, "reduced_count": k,
                     "holes_after_actual_debit": holes,
                     "true_refill_given_empty": elig,
                     "three_probe_false_reject_inside": misses,
                     "three_probe_false_accept_outside": false_yes,
                     "three_probe_raw_refill_given_empty": trial,
                     "raw_over_true_refill": trial/elig,
                     "promised_15bit_masks_one_sided": len(accepted),
                     "full_uniform_given_empty_passing_one_sided": sum(full_yes),
                     "full_uniform_given_empty_passing_as_inside": full_yes[1],
                     "full_uniform_double_pass": sum(full_yes)**2,
                     "seven_neighbour_counterexample_occupied_sites": seven,
                     "optimal_nonadaptive_subset_of_four_flat": cheapest_fixed_subset(words,holes)})
    return {"n": 128,"address_model": "physical trace-F_128 hyperplane, using F2^7 labels",
            "four_flat_noncentral_slots": 15,"affine_words": len(words),
            "punctured_minimum_distance": dmin,
            "punctured_three_flat_minimum_distance": min((u^v).bit_count() for u,v in
                combinations(evaluations(3).values(),2)),
            "rows": rows}


def ready(x):
    if isinstance(x, dict):
        return {key: ready(val) for key,val in x.items()}
    if isinstance(x, list):
        return [ready(v) for v in x]
    return {"fraction": str(x), "value": float(f"{float(x):.12g}")} if isinstance(x,F) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    answer = ready(calculate())
    path = HERE/"independent_results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != answer:
            raise SystemExit("independent results differ")
    else:
        path.write_text(json.dumps(answer,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("1877 independent", hashlib.sha256(json.dumps(answer,sort_keys=True).encode()).hexdigest()[:12])
