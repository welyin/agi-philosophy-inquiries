"""Explicit same-lineage right splits, source wiring, and an energy-resolved receiver."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


def birth(role, balance):
    cost = 1 - role
    assert balance >= cost
    return (role, 1-role), balance-cost


def thermal_edges(w, b):
    # g*tau = pi/sqrt(2), receiver starts in the occupation b.
    arg = math.pi*math.sqrt((w+b)/2)
    if (w, b) in [(0, 0), (6, 1)]:
        return [(0, 1.0)]
    return [(0, math.cos(arg)), (1-2*b, math.sin(arg))]


def simulate(w0, source, spectator, wiring, bath, q, stamp=False):
    """Return the two coded output words, all block balances, or a heralded shortage."""
    roots = (source, spectator)
    assigned = (1,0) if wiring == "signal_isolated" else (0,1)
    stores = [w0,1]
    pairs = []
    for role, bank in zip(roots, assigned):
        pair, stores[bank] = birth(role, stores[bank])
        pairs.append(pair)
    post_seed = tuple(stores)
    first = []
    for role in pairs[0]:
        pair, stores[0] = birth(role, stores[0])
        first.append(pair)
    before_heat = stores[0]
    stores[0] -= q
    assert 0 <= stores[0] <= 6 and 0 <= bath+q <= 1
    if stores[0] < 1:
        return before_heat, None
    triples = []
    for a, b in first:
        pair, stores[0] = birth(b, stores[0])
        triples.append((a, *pair))
    assert sorted(triples) == [(0,1,0),(1,0,1)]
    end_bus = stores[0]
    # Reverse the two right births at each stage, then undo each first seed.
    for a,b,c in reversed(triples):
        assert c == 1-b
        stores[0] += 1-b
    for a,b in reversed(first):
        assert b == 1-a
        stores[0] += 1-a
    for pair, bank in reversed(list(zip(pairs, assigned))):
        assert pair[1] == 1-pair[0]
        stores[bank] += 1-pair[0]
    assert stores == [w0-q,1]
    key = (post_seed[0], before_heat, q, end_bus, stores[0], bath, bath+q)
    if stamp:
        key += (pairs[0][0],)
    return before_heat, key


def comparison(wiring):
    hist, per_role = {}, [dict(),dict()]
    for x,y,b in itertools.product((0,1),repeat=3):
        pre, _ = simulate(4,x,y,wiring,b,0)
        for q, amp in thermal_edges(pre,b):
            _, key = simulate(4,x,y,wiring,b,q)
            weight = (.75,.25)[b]*amp**2
            hist[key] = hist.get(key,0)+weight/4
            row = per_role[x]
            row[q] = row.get(q,0)+weight/2
    return hist, per_role


def compact(x):
    if isinstance(x, dict):
        return {str(k):compact(v) for k,v in x.items()}
    if isinstance(x, list):
        return [compact(v) for v in x]
    if isinstance(x, float):
        return round(x,11) or 0.0
    return x


def results():
    h0, safe = comparison("signal_isolated")
    h1, marked = comparison("signal_pays_big")
    assert set(h0) == set(h1) and max(abs(h0[k]-h1[k]) for k in h0) < 1e-14
    assert abs(sum(h0.values())-1) < 1e-14
    qplus = safe[1][1]
    assert abs(qplus-safe[0][1]) < 1e-14
    assert marked[0][1] < 1e-25 and abs(marked[1][1]-2*qplus) < 1e-14
    # The permanent paid heat ticket alone bounds deterministic Choi return.
    affinity = sum(math.sqrt(marked[0][q]*marked[1][q]) for q in (-1,0,1))
    # During the main transaction the signal in the safe circuit is factorized
    # (up to its retained first loan), even when the heat and source are purified.
    edge_prob = {q: (.75 if q == 1 else .25)*amp**2
                 for b in (0,1) for q,amp in thermal_edges(1,b) if q != 0}
    # At n=2 in a protected direct pair, the real second split is short after +heat.
    no_extra = 1-edge_prob[1]
    # At n=4, both internal roots ready, spectator absent, midpoint = 3.
    stable = {q:(.75 if q == 1 else .25)*amp**2
              for b in (0,1) for q,amp in thermal_edges(3,b) if q != 0}
    stable[0] = 1-sum(stable.values())
    return compact({"source_excited_role":1, "receiver_excited_probability":.25,
                    "single_isolated_seed_loan_main_store_4_heat":stable,
                    "common_checkpoint_keys_including_receiver_initial_final":len(h0),
                    "largest_public_probability_discrepancy":max(abs(h0[k]-h1[k]) for k in h0),
                    "unconditional_heat":{q:(marked[0][q]+marked[1][q])/2 for q in (-1,0,1)},
                    "heat_conditional_signal_0_1_protected":safe,
                    "heat_conditional_signal_0_1_exposed":marked,
                    "Bell_and_positive_heat_protected_or_exposed_best":[qplus,qplus/2],
                    "full_opportunity_partner_bound_exposed_from_signed_heat_only":(1+affinity)/2,
                    "single_isolated_seed_main_store_2_failure_or_completion":[edge_prob[1],no_extra],
                    "protected_after_first_named_pointer_mark_0_halfpi_pi_over_3":
                        [(1+abs(math.cos(a)))/2 for a in (0,math.pi/2,math.pi/3)]})


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    data=(json.dumps(results(),indent=2,ensure_ascii=False)+"\n").encode()
    path=Path(__file__).with_name("independent_results.json")
    if args.check:
        if path.read_bytes()!=data:
            raise SystemExit("independent results differ")
    else:
        path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
