"""Four addressed Gibbs marginals and the genuine payment pages of round 2174."""
import argparse
import hashlib
import itertools
import json
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITES = ("U", "V", "B", "C")
BITS = (0, 1)
HALF = F(1, 2)
ALPHA_TIMES = (0, 2, 3, 1)


def stock(x, y, swap):
    u = int((x ^ y) == 0)
    v = int((x ^ ALPHA_TIMES[y]) == 1)
    return (v, u, int(x == 0), int(y == 0)) if swap else (
        u, v, int(x == 0), int(y == 0))


def page_prob(occupation, result):
    paid = occupation * HALF
    return paid if result else 1 - paid


def product_cells():
    return [(bits, F(3 ** (4 - sum(bits)), 4 ** 4))
            for bits in itertools.product(BITS, repeat=4)]


def marginals(rows):
    tables = {}
    for pair in itertools.combinations(range(4), 2):
        key = SITES[pair[0]] + SITES[pair[1]]
        vals = [sum(p for bits, p in rows if tuple(bits[i] for i in pair) == ab)
                for ab in itertools.product(BITS, repeat=2)]
        assert vals == [F(9, 16), F(3, 16), F(3, 16), F(1, 16)]
        tables[key] = vals
    return tables


def score(rows):
    # The original business and its partner pass each paid/refunded or idle
    # branch. After refund the next attempt uses the original occupation.
    records = {f"{b}{c}": F(0) for b, c in itertools.product(BITS, repeat=2)}
    match = F(0)
    old_paid = F(0)
    # Form the joint of H, old U receipt, and next physical payment by address.
    costs = [[F(0) for _ in BITS] for _ in BITS]
    for bits, weight in rows:
        u, v, b, c = bits
        for fu, fb, fc in itertools.product(BITS, repeat=3):
            prob = (weight * page_prob(u, fu) * page_prob(b, fb)
                    * page_prob(c, fc))
            records[f"{fb}{fc}"] += prob
            if fb and fc:
                match += prob
                old_paid += prob * fu
                costs[fu][0] += prob * page_prob(u, 1)
                costs[fu][1] += prob * page_prob(v, 1)
    assert match == F(1, 64) and sum(records.values()) == 1

    def decide(on_zero, on_one):
        return sum(pu * costs[fu][0] + (1 - pu) * costs[fu][1]
                   for fu, pu in enumerate((on_zero, on_one)))

    policies = {
        "reuse_U": decide(1, 1),
        "spare_V": decide(0, 0),
        "blind_fair": decide(HALF, HALF),
        "timely_old_page": decide(F(1, 3), 1)}
    return {"bc_page_probabilities": records, "H": match,
            "old_U_paid_given_H": old_paid / match,
            "H_and_next_payment": policies,
            "next_payment_given_H": {k: v / match for k, v in policies.items()}}


def stringify(x):
    if isinstance(x, F):
        return str(x)
    if isinstance(x, dict):
        return {k: stringify(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [stringify(v) for v in x]
    return x


def run():
    rows = [[(stock(x, y, swap), F(1, 16))
             for x, y in itertools.product(range(4), repeat=2)]
            for swap in (False, True)]
    for (original, _), (swapped, _) in zip(*rows):
        assert sum(original) == sum(swapped)
    rows.append(product_cells())
    assert all(sum(p for _, p in r) == 1 for r in rows)
    names = ("I", "II", "iid_reference")
    tables = [marginals(r) for r in rows]
    assert tables[0] == tables[1] == tables[2]
    scored = dict(zip(names, (score(r) for r in rows)))
    assert all(v["bc_page_probabilities"] == scored["I"]["bc_page_probabilities"]
               for v in scored.values())
    key = "next_payment_given_H"
    assert [scored[name][key]["reuse_U"] for name in names] == [HALF, 0, F(1, 8)]
    assert [scored[name][key]["spare_V"] for name in names] == [0, HALF, F(1, 8)]
    assert all(scored[name][key]["timely_old_page"] == F(1, 3) for name in names[:2])
    # With a fair blind address only one named outcome is conclusive in each
    # hidden world; count complete independent four-cell trials, not H alone.
    n = 1
    while F(255, 256) ** n > F(1, 20):
        n += 1
    return stringify({"pair_order": ["00", "01", "10", "11"],
                      "all_three_sources_pair_marginals": tables[0],
                      "source_results": scored,
                      "minimax_conditional_without_old_page": F(1, 4),
                      "minimax_conditional_with_old_page": F(1, 3),
                      "independent_source_blocks_95pct_conclusive": n,
                      "max_native_two_body_thermal_pulses_all_four_rounds": 216})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(run(), indent=2, sort_keys=True) + "\n").encode()
    path = HERE / "independent_results.json"
    if args.check:
        if path.read_bytes() != raw:
            raise SystemExit("stored results differ")
    else:
        path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
