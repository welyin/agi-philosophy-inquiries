"""Four individually resonant, energy-conserving swaps with one paid preparation record."""

import argparse
import hashlib
import json
import math
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path


BITS = tuple(product(range(2), repeat=4))


def independent_hot(x):
    return F(2 ** (4 - sum(x)), 81)


def middle_order(x):
    return (x[1] - x[2]) * (-1) ** (x[0] + x[3])


def hot(x):
    return independent_hot(x) + F(middle_order(x), 81)


def cold(x):
    return F(3 ** (4 - sum(x)), 256)


def ticket_preparation():
    """Move one real ticket between paired equal-energy hot configurations."""
    by_word = {}
    addresses = {}
    for digits in product(range(3), repeat=4):
        state = tuple(int(d == 0) for d in digits)
        by_word[digits] = state
        addresses.setdefault(state, []).append(digits)
    for state, tickets in addresses.items():
        if middle_order(state) < 0:
            i, j, k, l = state
            replacement = (i, k, j, l)
            assert sum(state) == sum(replacement) and middle_order(replacement) == 1
            by_word[tickets[0]] = replacement
    tally = Counter(by_word.values())
    assert all(F(tally[x], 81) == hot(x) > 0 for x in BITS)
    return len(by_word)


def read_starts(distribution, sites, mode):
    probabilities = Counter()
    for x, y in product(BITS, repeat=2):
        xx = tuple(x[i] for i in sites)
        yy = tuple(y[i] for i in sites)
        if mode == "full":
            outcome = (xx, yy)
        elif mode == "inventories":
            outcome = (sum(xx), sum(yy))
        else:
            outcome = tuple(a - b for a, b in zip(xx, yy))
        probabilities[outcome] += distribution(x) * cold(y)
    assert sum(probabilities.values()) == 1
    return probabilities


def binomial_tail(n, threshold, p):
    return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k)
               for k in range(threshold, n + 1))


def observed_rank():
    rows = []
    for index in (0, 1):
        for outcome in product(range(2), repeat=3):
            rows.append([F(x[index:index + 3] == outcome) for x in BITS])
    rows.extend([[F(sum(x) == n) for x in BITS] for n in range(5)])
    rank = 0
    for col in range(len(BITS)):
        pivot = next((i for i in range(rank, len(rows)) if rows[i][col]), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        rows[rank] = [v / rows[rank][col] for v in rows[rank]]
        for i in range(rank + 1, len(rows)):
            scale = rows[i][col]
            rows[i] = [v - scale * p for v, p in zip(rows[i], rows[rank])]
        rank += 1
    return rank


def calculated():
    tickets = ticket_preparation()
    rank = observed_rank()
    assert rank == len(BITS) - 1
    eta_min = max(-independent_hot(x) for x in BITS if middle_order(x) > 0)
    eta_max = min(independent_hot(x) for x in BITS if middle_order(x) < 0)
    assert (eta_min, eta_max) == (F(-2, 81), F(2, 81))
    expectation_m = sum(hot(x) * middle_order(x) for x in BITS)
    assert expectation_m == F(8, 81)
    intervals = [tuple(range(i, j)) for i in range(4) for j in range(i + 1, 5)]
    for group in intervals:
        entire = len(group) == 4
        if not entire:
            assert read_starts(hot, group, "full") == read_starts(independent_hot, group, "full")
        totals = read_starts(hot, group, "inventories")
        assert totals == read_starts(independent_hot, group, "inventories")
        net = Counter()
        for (x, y), prob in totals.items():
            net[x - y] += prob
        assert all(prob / net[-q] == F(3, 2) ** q for q, prob in net.items())
    for group in combinations(range(4), 2):
        assert read_starts(hot, group, "full") == read_starts(independent_hot, group, "full")

    fwd = read_starts(hot, range(4), "heat")
    rev = read_starts(hot, (3, 2, 1, 0), "heat")
    chosen = (1, -1, 1, -1)
    opposite = tuple(-q for q in chosen)
    records = []
    for values in (chosen, opposite):
        backward_chronological = tuple(-q for q in reversed(values))
        pf, pr = fwd[values], rev[backward_chronological]
        counts = sum(1 for x, y in product(BITS, repeat=2)
                     if tuple(a - b for a, b in zip(x, y)) == values and sum(x) == sum(y) == 2)
        assert counts == 1
        records.append({
            "forward_heat_in_named_order": list(values),
            "reverse_heat_in_reverse_time_order": list(backward_chronological),
            "forward_probability": str(pf), "inverse_protocol_probability": str(pr),
            "ratio": str(pf / pr), "outgoing_cold_excitation_count": 2,
        })
    assert records[0]["ratio"] == "5/3" and records[1]["ratio"] == "3/5"
    tag = fwd[chosen] + fwd[opposite]
    signed_fraction = fwd[chosen] / tag
    assert tag == F(1, 288) and signed_fraction == F(5, 8)
    factor = {x: hot(x) / independent_hot(x) for x in BITS}
    direct_kl = 0.0
    inverse_norm = F(0)
    for x, y in product(BITS, repeat=2):
        probability = hot(x) * cold(y)
        real_inverse = hot(y) * cold(x)
        ratio = F(3, 2) ** (sum(x) - sum(y)) * factor[x] / factor[y]
        assert ratio == probability / real_inverse
        inverse_norm += probability / ratio
        direct_kl += float(probability) * math.log(float(ratio))
    assert inverse_norm == 1
    hidden_preparation = sum(float(hot(x)) * math.log(float(factor[x])) for x in BITS)
    cold_facing = -sum(float(cold(x)) * math.log(float(factor[x])) for x in BITS)
    coarse_kl = math.log(1.5) / 3
    assert abs(direct_kl - (coarse_kl + hidden_preparation + cold_facing)) < 1.e-12
    return {
        "hot_preparation_tickets": tickets, "cold_preparation_tickets": 256,
        "rank_of_prefix_suffix_and_total_count_map_on_sixteen_probabilities": rank,
        "remaining_dimension": len(BITS) - rank,
        "eta_positivity_interval": [str(eta_min), str(eta_max)],
        "single_path_odds_endpoints": [
            str((F(4, 81) + v) / (F(4, 81) - v)) for v in (eta_min, eta_max)
        ],
        "paid_four_address_readout_mean": str(expectation_m),
        "exact_verified_intervals_energy_totals": len(intervals),
        "exact_verified_proper_contiguous_joint_records": len(intervals) - 1,
        "exact_verified_two_site_joint_records": math.comb(4, 2),
        "path_challenges": records, "tag_probability_single_forward_batch": str(tag),
        "plus_given_either_record": str(signed_fraction),
        "expected_independent_starts_to_obtain_128_tags": int(F(128) / tag),
        "probability_at_least_74_plus_among_128_independent_tags": {
            "product": round(float(binomial_tail(128, 74, F(1, 2))), 10),
            "correlated": round(float(binomial_tail(128, 74, signed_fraction)), 10),
        },
        "entropy_nats": {
            "hot_preparation_relative_to_product_at_equal_energy": round(hidden_preparation, 10),
            "net_heat_forward_reverse_divergence": round(coarse_kl, 10),
            "complete_incident_energy_records_divergence": round(direct_kl, 10),
            "additional_divergence_in_complete_records": round(hidden_preparation + cold_facing, 10),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculated(), indent=2, sort_keys=True) + "\n").encode("utf-8")
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        if path.read_bytes() != data:
            raise SystemExit("stored results differ")
    else:
        path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
