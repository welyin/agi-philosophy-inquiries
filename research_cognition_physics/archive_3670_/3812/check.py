"""Five physical thermal bits, four returning addresses and explicitly enabled swaps."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def calculate():
    config = read(HERE/"inputs.json")
    prev = (HERE/config["preceding"]).resolve()
    setup = read(prev)
    base = read(prev.parent/setup["base"])
    mech = read(prev.parent/setup["mechanics"])
    gap = base["Planck_Js"]*read(prev.parent/setup["source"])["marker_gap_Hz"]
    dt = setup["slot_s"]
    slots = setup["number_slots"]
    a = -math.expm1(-dt*mech["recovery_rate_s"])
    q = 1/(1+math.exp(gap/(base["Boltzmann_J_per_K"]*mech["temperature_K"])))
    cold = 1/(1+math.exp(gap/(base["Boltzmann_J_per_K"]*setup["cold_preparation_K"])))
    hot = 2*q-cold
    n = config["bank_size_per_side"]
    assert n == 2
    addrs = tuple(range(1,2*n+1))
    right, left = addrs[:n], addrs[n:]
    states = np.arange(2**(1+2*n))
    bits = (states[:, None] >> np.arange(1+2*n)) & 1
    swaps = {}
    for j in addrs:
        changed = bits[:,0]^bits[:,j]
        swaps[j] = states ^ (changed | (changed << j))
        np.testing.assert_equal(bits.sum(axis=1), bits[swaps[j]].sum(axis=1))
    factor = 1-a/(2*n)
    pre = a*a/4
    fresh = pre*(hot-cold)
    raw_half = 2*(setup["independent_incoming_occupation_halfwidth"]+setup["common_occupation_halfwidth"])
    error = setup["example_false_gate_records_total_prob"]

    def initial(scramble, w):
        fixed_sides = tuple(itertools.combinations(addrs,n)) if scramble else (right,)
        dist = np.zeros(len(states))
        for hot_ports in fixed_sides:
            qs = np.array([w]+[hot if j in hot_ports else cold for j in addrs])
            dist += np.where(bits==1, qs, 1-qs).prod(axis=1)/len(fixed_sides)
        return dist

    def read_pairs(p):
        values = []
        for first, second in ((right,left),(left,right)):
            prob = 0.
            for j, ell in itertools.product(first,second):
                first_out = swaps[j]
                final = swaps[ell][first_out]
                # Second returning cell is excited, work is now in the ground state.
                hit = (bits[final,ell]==1)&(bits[final,0]==0)
                prob += p[hit].sum()*(a/len(addrs))**2
            values.append(prob)
        return values

    def evolve(p):
        return (1-a)*p + sum(a/len(addrs)*p[swaps[j]] for j in addrs)

    def trial(scramble,w):
        dist = initial(scramble,w)
        start = dist@bits
        delta = 0. if scramble else hot-cold
        log = {}
        trace = []
        accumulated = np.zeros(2)
        for k in range(slots+1):
            occupation = dist@bits
            trace.append(float(occupation[0]))
            np.testing.assert_allclose(occupation[list(right)].mean()-occupation[list(left)].mean(),delta*factor**k,atol=1e-14)
            if k in config["trace_check_prior_ticks"]:
                np.testing.assert_allclose(dist.sum(),1,atol=1e-14)
                np.testing.assert_allclose(occupation.sum(),start.sum(),atol=1e-14)
            if k in config["windows_after_ticks"]:
                pair = read_pairs(dist)
                np.testing.assert_allclose(pair[0]-pair[1],pre*delta*factor**k,atol=1e-14)
                log[str(k)] = {"RL_LR":[round(x,12) for x in pair], "signed":round(pair[0]-pair[1],12)}
            if k == slots:
                break
            next_dist = evolve(dist)
            currents = [sum(a/len(addrs)*(occupation[j]-occupation[0]) for j in bank) for bank in (right,left)]
            change = occupation-next_dist@bits
            np.testing.assert_allclose([change[list(right)].sum(),change[list(left)].sum()],currents,atol=1e-14)
            np.testing.assert_allclose(-change[0],sum(currents),atol=1e-14)
            if w==q:
                np.testing.assert_allclose(currents,[a*delta*factor**k/4,-a*delta*factor**k/4],atol=1e-14)
            accumulated += currents
            dist = next_dist
        np.testing.assert_allclose(accumulated,[sum((start-dist@bits)[list(ix)]) for ix in (right,left)],atol=1e-14)
        return log, trace, accumulated

    mixed, mixed_trace, mixed_sum = trial(True,q)
    split, split_trace, split_sum = trial(False,q)
    cold_split, cold_trace, _ = trial(False,0.)
    cold_mixed, cold_mixed_trace, _ = trial(True,0.)
    np.testing.assert_allclose(mixed_trace,split_trace,atol=1e-14)
    np.testing.assert_allclose(cold_trace,cold_mixed_trace,atol=1e-14)
    np.testing.assert_allclose(mixed_sum,0,atol=1e-14)
    for k in split:
        assert cold_split[k]["signed"] == split[k]["signed"]
        assert cold_mixed[k]["signed"] == mixed[k]["signed"]

    def interval(k):
        r = factor**k
        halfwidth = pre*raw_half*r+error
        return (fresh*r-halfwidth,fresh*r+halfwidth)

    old = interval(0)
    k = config["windows_after_ticks"][-1]
    late = interval(k)
    gap_prob = old[0]-late[1]
    assert gap_prob>0
    threshold = next(j for j in range(slots-1) if old[0]>interval(j)[1])
    j0 = a*(hot-cold)*gap/(4*dt)
    baseline_fresh = j0*slots*dt
    bank_cap = n*(hot-q)*gap
    finite = split_sum[0]*gap
    np.testing.assert_allclose(finite,bank_cap*(1-factor**slots),rtol=1e-13,atol=0)
    return {"addressed_inventory_per_side":n,"retention_per_slot":round(factor,12),
            "late_over_early_signed":round(factor**k,12),
            "two_windows_mixed":mixed,"two_windows_split":split,
            "signed_readout_fresh_late_band":list(map(lambda x:round(x,12),old)),
            "signed_readout_reuse_late_band":list(map(lambda x:round(x,12),late)),
            "late_separation":round(gap_prob,12),
            "first_separated_window_starts_at_slot_1_based":threshold+1,
            "hoeffding_trials_5pct_two_sided_midpoint":math.ceil(8*math.log(40)/gap_prob**2),
            "uniform_selected_donor_has_had_prior_enabled_visit_at_late_start":round(1-factor**k,12),
            "energy_J":{"gap":float(f"{gap:.12g}"),
                        "right_net_20slots_reuse":float(f"{finite:.12g}"),
                        "left_net_20slots_reuse":float(f"{split_sum[1]*gap:.12g}"),
                        "right_net_20slots_fresh":float(f"{baseline_fresh:.12g}"),
                        "right_net_last_two_slots_reuse":float(f"{j0*dt*factor**k*(1+factor):.12g}"),
                        "right_net_last_two_slots_fresh":float(f"{2*j0*dt:.12g}"),
                        "right_net_all_slots_limiting_mean":float(f"{bank_cap:.12g}")},
            "right_mean_power_first_and_nineteenth_slot_W":[float(f"{j0:.12g}"),float(f"{j0*factor**k:.12g}")],
            "fresh_replacement_exceeds_reuse_asymptotic_mean_at_slot":math.floor(bank_cap/(j0*dt))+1}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    path=HERE/"results.json"
    if args.check:
        assert result==read(path)
    else:
        with path.open("x",encoding="utf8",newline="\n") as output:
            output.write(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False))
