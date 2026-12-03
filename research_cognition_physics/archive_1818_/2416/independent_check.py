"""Exact path counts on two eight-slot stores, with or without a retained neutral page."""

from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
from math import comb, ceil, log
from pathlib import Path
import argparse
import json


TICKS = (1, 2, 8, 32, 128)
DEN = 512
STATES = [(g, a, f) for g in (4, 6) for f in range(g+1)
          for a in range(7-f)]


def weights(s):
    g, a, f = s
    return comb(8,a)*comb(8,6-f-a)*comb(g,f)


def transitions(s, gate):
    g, a, f = s
    b = 6 - a - f
    moves = [((g,a-1,f), 2*a*(8-b)), ((g,a+1,f), 2*(8-a)*b),
             ((g,a-1,f+1), 2*a*(g-f)), ((g,a+1,f-1), 2*(8-a)*f)]
    if not f:
        moves.append(((10-g,a,0),gate))
    row = {dest: n for dest, n in moves if n}
    row[s] = DEN-sum(row.values())
    assert row[s] >= 0 and all(dest in STATES for dest in row)
    return row


def rows(gate):
    table = {s:transitions(s, gate) for s in STATES}
    for s, entries in table.items():
        for t, n in entries.items():
            assert weights(s)*n == weights(t)*table[t][s]
    return table


def counts(table, a0):
    # Keep "ever visited shape six" separate even after a real return.
    current = {((4,a0,0), False):1}
    report = {}
    for k in range(1,max(TICKS)+1):
        nxt = defaultdict(int)
        for (s, hit), count in current.items():
            for t, n in table[s].items():
                nxt[t, hit or t[0] == 6] += n*count
        current = nxt
        if k in TICKS:
            total = DEN**k
            assert sum(current.values()) == total
            present = sum(n for (s,h), n in current.items() if s[0] == 6)
            ever = sum(n for (s,h), n in current.items() if h)
            report[k] = (F(present,total),F(ever,total))
    return report


def values(pair, k):
    return [str(v) for v in pair] if k<=2 else [round(float(v),12) for v in pair]


def solve():
    no, std, yes = (rows(n) for n in (0,128,256))
    for s in STATES:
        for t in STATES:
            assert 2*std[s].get(t,0) == no[s].get(t,0)+yes[s].get(t,0)
    assert 6**2 + 10**2 == 136
    results = {}
    for side, initial in (("A",6),("B",0)):
        ideal = counts(std,initial)
        with_permission = counts(yes,initial)
        locked = counts(no,initial)
        kept = {k:tuple((x+y)/2 for x,y in zip(with_permission[k],locked[k]))
                for k in TICKS}
        assert all(pair == (0,0) for pair in locked.values())
        assert ideal[1] == kept[1] == (F(1,4),F(1,4))
        assert ideal[2][0]-kept[2][0] == F(1,8)
        assert ideal[2][1]-kept[2][1] == F(1,16)
        assert ideal[2][1]-ideal[2][0] == F(1,16)
        assert kept[2][1]-kept[2][0] == F(1,8)
        assert ideal[128][1] > F(7,8)
        results[side] = [{"ticks":k,"original_present_and_ever":values(ideal[k], k),
                          "old_page_present_and_ever":values(kept[k], k)} for k in TICKS]
    equilibrium = F(comb(22,6), comb(20,6)+comb(22,6))
    # A false old page and a true original each lie at least 3/16 from threshold.
    midpoint = F(11,16)
    tolerance = F(3,16)
    num_independent = ceil(log(2/.05)/(2*float(tolerance)**2))
    return {"two_stores_total_energy":6,"number_of_lumped_states":len(STATES),
            "nominal_shape6_probability_uniform_shell":str(equilibrium),
            "preserved_one_step_transition_kernel_denominator":DEN,
            "first_hit_and_endpoint_by_initial_store":results,
            "two_tick_return_original_and_old_page":["1/16","1/8"],
            "128_tick_all_start_cutoff":str(midpoint),
            "independent_restarts_for_two_one_sided_errors_total_below_5_percent":num_independent}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = (json.dumps(solve(), ensure_ascii=False, indent=2,allow_nan=False)+"\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if args.check or path.exists():
        if path.read_bytes()!=content:
            raise SystemExit("2416 independent result differs")
    else:
        with path.open("xb") as target:
            target.write(content)
    print("2416 independent",sha256(content).hexdigest()[:12])
