"""A single eight-gap carrier and two requests chosen after separation."""
import argparse
from fractions import Fraction as F
import hashlib
from itertools import product
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETTINGS = list(product(range(2), repeat=2))


def load(round_no, filename):
    return json.loads((next(HERE.parent.parent.glob("archive_*/" + str(round_no))) / filename).read_bytes())


def gibbs(top, ratio):
    weights = [ratio**i for i in range(top+1)]
    return [x/sum(weights) for x in weights]


def distribution(request, timely, left_first):
    """One paid carrier. The winner receives 8; unapplied or in-transit energy is kept."""
    winner = None
    priority = 0 if left_first else 1
    if request[priority]:
        winner = priority
    elif timely and request[1-priority]:
        winner = 1-priority
    paid = tuple(int(winner == i) for i in range(2))
    escrow = 8*(winner is None)
    assert 6 + escrow + 8*sum(paid) == 14
    assert all(not pay or req for pay,req in zip(paid,request))
    return paid


def weighted_table(timely, left_probability):
    table = {}
    for x in SETTINGS:
        row = [F(0)]*3  # none, L only, R only
        for left_first, weight in [(True,left_probability),(False,1-left_probability)]:
            left,right = distribution(x,timely,left_first)
            row[left + 2*right] += weight
        table[x] = row
    return table


def metrics(table):
    success = []
    filled_all = []
    physical = []
    for x in SETTINGS:
        none,left,right = table[x]
        paid = left+right
        physical.append(paid)
        success.append(paid if any(x) else none)
        filled_all.append([none, paid, F(0)][sum(x)])
    return dict(one_if_requested_all_four=sum(success)/4,
                one_if_requested_given_nonempty=sum(success[1:])/3,
                actual_payment_all_four=sum(physical)/4,
                all_requests_filled_all_four=sum(filled_all)/4,
                single_request_worst=min(success[1], success[2]),
                both_request_one=success[3], success_by_request=success,
                destination_by_00_01_10_11=list(table.values()))


def calculate():
    thermal = load(2225,"inputs.json")
    earlier = load(2231,"results.json")
    record = load(2307,"results.json")
    work = gibbs(thermal["work_top"], F(*thermal["gibbs_ratio_work"]))
    receiver = gibbs(thermal["radiation_top"], F(*thermal["gibbs_ratio_radiation"]))
    active = len(receiver)//6*6
    source_fraction = F(1,3)*F(1,2)*sum(work[11:])*receiver[0]*sum(receiver[:active])
    all_receiving_bins = source_fraction*sum(receiver[:19])/receiver[0]
    assert abs(float(all_receiving_bins)-record["base_active_fraction_before_readers"])<5e-11
    endings = [row for group in earlier["active"]["ends"].values() for row in group]
    assert all(row[3] for row in endings) and {row[2] for row in endings} == {14}
    ceiling = record["results"][0]["joint_Bell_ceiling"]
    assert record["results"][0]["disagreement"] == 0 and record["old_per_shell_rate"]==.375

    short = metrics(weighted_table(False,F(1,2)))
    long = metrics(weighted_table(True,F(1,2)))
    left_priority = metrics(weighted_table(True,F(1)))
    assert short["one_if_requested_all_four"] == F(3,4)
    assert short["one_if_requested_given_nonempty"] == F(2,3)
    assert short["all_requests_filled_all_four"] == F(1,2)
    assert short["actual_payment_all_four"] == F(1,2)
    assert long["one_if_requested_all_four"] == 1 and long["both_request_one"] == 1
    assert long["destination_by_00_01_10_11"][-1] == [0,F(1,2),F(1,2)]
    assert left_priority["destination_by_00_01_10_11"][-1] == [0,1,0]

    # Choose later controls v independently; condition on each previously existing physical page.
    flips = {}
    for y in [0,1]:
        for route in [0,1]:
            for v in SETTINGS:
                receipts = [y,y]
                requests = tuple(v[i]^receipts[i] for i in range(2))
                outputs = distribution(requests, False, route==0)
                for i in range(2):
                    changed = list(requests)
                    changed[i] ^= 1
                    observed = distribution(changed, False, route==0)
                    effect = 8*(observed[i]-outputs[i])*(1-2*requests[i])
                    assert effect == 8*(route==i) and observed[1-i] == outputs[1-i]
                    flips.setdefault(i,[]).append(effect)
    return dict(ready_initial_receiving_bin_zero=source_fraction,
                ready_including_other_receiving_bins=all_receiving_bins,
                short_deadline=short, long_fair_priority=long, long_left_priority=left_priority,
                true_page_intervention_energy_contrasts_in_gap=
                [F(sum(flips[i]),len(flips[i])) for i in range(2)],
                inherited_conditional_bell=ceiling,
                short_bell_and_any_real_payment=float(source_fraction)*ceiling/2,
                long_bell_and_any_real_payment=float(source_fraction)*ceiling*3/4,
                short_bell_and_protocol_correct=float(source_fraction)*ceiling*3/4,
                long_bell_and_protocol_correct=float(source_fraction)*ceiling,
                loss_example_uniform_score_for_fixed_left_priority_and_90pct_transit=F(39,40),
                sum_directional_probability_changes_at_singles_092_double_double_001=F(83,100))


def rounded(v):
    if isinstance(v, dict):
        return {k:rounded(value) for k,value in v.items()}
    if isinstance(v, list):
        return [rounded(value) for value in v]
    if isinstance(v, (F,float)):
        return round(float(v),12)
    return v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(rounded(calculate()), sort_keys=True, indent=2)+"\n").encode()
    target = HERE/"independent_results.json"
    if args.check:
        if raw != target.read_bytes():
            raise SystemExit("replay differs")
    else:
        target.write_bytes(raw)
    print("2308 independent",hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
