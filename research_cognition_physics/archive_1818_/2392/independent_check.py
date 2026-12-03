"""旧付款记录与原热物料伙伴的可恢复性。默认首次冻结，--check 比较原字节。"""
import argparse
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
import hashlib
import json
from math import log2, prod
from pathlib import Path


@lru_cache(maxsize=None)
def next_routes(permutation, local_sites):
    first_port = local_sites
    second_port = local_sites + 1
    results = []
    for first in range(local_sites):
        for second in range(local_sites):
            ports = list(permutation)
            ports[first_port], ports[first] = ports[first], ports[first_port]
            ports[second_port], ports[second] = ports[second], ports[second_port]
            results.append((tuple(ports), ports[second_port]))
    return results


def probability_text(value):
    return {"exact": str(value), "decimal": round(float(value), 12)}


def binary_entropy(p):
    return -float(p) * log2(float(p)) - float(1 - p) * log2(float(1 - p))


def audit(local_sites, generations=6):
    probs = [F(2, 5)] * local_sites + [F(1, 4)] * 2
    origin = tuple(range(len(probs)))
    states = {(origin, 0): 1}
    history = []
    first_and_second_due = F(0)
    cumulative_paid = F(0)
    for step in range(1, generations + 1):
        updated = Counter()
        total = 0
        population_sum = F(0)
        for (permutation, seen), count in states.items():
            for after, observed in next_routes(permutation, local_sites):
                updated[after, seen | (1 << observed)] += count
                population_sum += count * probs[observed]
                total += count
                if step == 2:
                    earlier = seen.bit_length() - 1
                    joint = probs[observed] if earlier == observed else probs[observed] * probs[earlier]
                    first_and_second_due += count * joint
        assert total == local_sites ** (2 * step)
        if step == 2:
            first_and_second_due /= total
        cumulative_paid += population_sum / total
        mask_counts = Counter()
        for (_, observed), count in updated.items():
            mask_counts[observed] += count
        count_distribution = Counter()
        fidelity = F(0)
        posterior_entropy = 0.0
        for bitmask, count in sorted(mask_counts.items()):
            observed = [i for i in origin if bitmask & (1 << i)]
            count_distribution[len(observed)] += count
            collision = prod(probs[i] ** 2 + (1 - probs[i]) ** 2 for i in observed)
            fidelity += count * collision
            posterior_entropy += count / total * sum(binary_entropy(probs[i]) for i in observed)
        history.append({
            "generation": step,
            "paid_mean_if_funded_each_time": probability_text(cumulative_paid),
            "max_mean_purified_return_overlap": probability_text(fidelity / total),
            "payment_word_entropy_given_addresses_bits": round(posterior_entropy, 11),
            "distinct_origins_probability": {
                str(size): str(F(count, total)) for size, count in sorted(count_distribution.items())
            },
        })
        states = updated
    return {
        "conditional_on_entry_into_local_protocol": True,
        "one_funded_weight_two_requests_shortage": probability_text(first_and_second_due),
        "history": history,
    }


def run():
    table = {str(n): audit(n) for n in (1, 3)}
    one = table["1"]
    assert one["one_funded_weight_two_requests_shortage"]["exact"] == "1/10"
    assert one["history"][2]["max_mean_purified_return_overlap"]["exact"] == "13/64"
    assert one["history"][5]["paid_mean_if_funded_each_time"]["exact"] == "9/5"
    assert one["history"][2]["payment_word_entropy_given_addresses_bits"] == one["history"][5]["payment_word_entropy_given_addresses_bits"]
    return {"round": 2392, "audit": "Exact energy permutation with durable payments", "local_sizes": table}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        if payload != path.read_bytes():
            raise SystemExit("2392 independent result mismatch")
    else:
        with path.open("xb") as out:
            out.write(payload)
    print("2392 independent", hashlib.sha256(payload).hexdigest()[:12])
