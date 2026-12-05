"""Independent resonant energy meters on the same four recoverable packet inventory."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from itertools import combinations, product
from math import ceil, log
from pathlib import Path


HERE=Path(__file__).resolve().parent
BITS=list(product((0,1),repeat=2))


def energy_meter(source,probe,gated):
    # A clean neutral flag computes the trigger. Both real kinetic pairs swap under it.
    # Erasure uses the predicate on the outgoing states, including rejected inputs.
    predicate=lambda a,b: len(set(a))==1 and len(set(b))==1
    flag=int(predicate(source,probe)) if gated else 1
    if flag:
        new_source,new_probe=probe,source
    else:
        new_source,new_probe=source,probe
    if gated:
        flag^=int(predicate(new_source,new_probe))
        assert flag==0
    assert sum(source)+sum(probe)==sum(new_source)+sum(new_probe)
    return new_source,new_probe


def enumerate_inventory(expanded):
    micro=[]
    for stop in BITS:
        for tags in product(range(3),repeat=4):
            if any(tags.count(j+1)+stop[j]!=1 for j in (0,1)):
                continue
            for high in combinations(range(4),2-sum(stop)):
                modes=tuple(int(j in high) for j in range(4))
                if expanded or all(bool(t)==bool(e) for t,e in zip(tags,modes)):
                    micro.append((stop,tags,modes))
    return micro


def measure(micro,m,hot,gated):
    table=[0]*(m+1)
    sample=list(combinations(range(4),m))
    probe=(hot,)*m
    for _,_,modes in micro:
        for addresses in sample:
            supply=tuple(modes[j] for j in addresses)
            rem,final=energy_meter(supply,probe,gated)
            assert energy_meter(rem,final,gated)==(supply,probe)
            table[sum(final)]+=1
    return [F(n,len(micro)*len(sample)) for n in table]


def infer_distribution(p,r):
    assert r!=1
    b=r*(1-2*p)/(1-r)
    return [1-4*p+6*b,4*p-12*b,6*b],b


def ratio_band(a,b,err):
    return [(float(a)-err)/(float(b)+err),(float(a)+err)/(float(b)-err)]


def run_case(micro,expected,err):
    counts=[sum(stop==s for stop,_,_ in micro) for s in BITS]
    assert counts==expected
    one=measure(micro,1,0,False)[1]
    cold=measure(micro,2,0,True)
    hot=measure(micro,2,1,True)
    ungated=measure(micro,2,0,False)
    assert cold[1]==hot[1]==0
    a,b=1-one,cold[2]
    d=hot[0]
    assert d==1-2*one+b
    r=b/d
    inferred,_=infer_distribution(one,r)
    checked=[F(sum(sum(m)==i for _,_,m in micro),len(micro)) for i in range(3)]
    assert inferred==checked and checked[0]==F(counts[-1],len(micro))
    reverse3=measure(micro,3,1,False)[0]
    assert measure(micro,3,0,False)[3]==0 and reverse3==1-3*one+3*b
    single=ratio_band(one,a,err)
    pair=ratio_band(b,d,err)
    assert single[0]**2>pair[1]
    return {"stationary_stop_counts":counts,
            "one_gap_absorption_release":list(map(str,[one,a])),
            "two_gap_absorption_release":list(map(str,[b,d])),
            "one_gap_squared_odds":str((one/a)**2),"two_gap_odds":str(r),
            "beta_times_epsilon_for_one_two":[round(log(float(a/one)),10),round(log(float(d/b))/2,10)],
            "finite_error_squared_one_odds_interval":[round(z**2,9) for z in single],
            "finite_error_two_odds_interval":[round(z,9) for z in pair],
            "ungated_two_cell_cold_final_0_1_2":list(map(str,ungated)),
            "kinetic_high_count_0_1_2_from_two_meters":list(map(str,inferred)),
            "three_cell_3gap_absorption_release":["0",str(reverse3)],
            "covariance_between_random_distinct_packet_occupancies":str(b-one**2)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    inv=json.loads((HERE/cfg["inventory"]).read_bytes())
    assert inv["packet_count"]==4 and inv["tagged_kinetic"]-inv["low_kinetic"]==inv["stop_gap"]==2.5
    assert inv["charges"]==[1,1]
    old=json.loads((HERE/cfg["original_stationary"]).read_bytes())
    expanded=json.loads((HERE/cfg["exchangeable_stationary"]).read_bytes())
    err=cfg["independent_total_probability_uncertainty"]
    result={"fixed_kinetic_offsets":run_case(enumerate_inventory(False),old["stop_counts_00_01_10_11"],err),
            "enabled_two_packet_kinetic_exchange":run_case(enumerate_inventory(True),
                 expanded["added_reciprocal_kinetic_mode_exchange"]["stationary_counts"],err)}
    # The neutral gate is an energy-conserving basis permutation on its full domain.
    for m in (1,2,3):
        for s in product((0,1),repeat=m):
            for p in product((0,1),repeat=m):
                x,y=energy_meter(s,p,True)
                assert energy_meter(x,y,True)==(s,p)
    result["sufficient_independent_trials_per_setting_for_family_sampling_budget"]=ceil(
        log(2*cfg["measured_rates_in_confidence_family"]/cfg["confidence_family_failure"])
        /(2*cfg["sampling_error_per_rate"]**2))
    raw=(json.dumps(result,indent=2)+"\n").encode()
    target=HERE/"results.json"
    if args.check:
        if target.read_bytes()!=raw:
            raise SystemExit("independent energy-meter returns disagree")
    else:
        target.write_bytes(raw)
    print("2096 physical one- and two-gap meters",hashlib.sha256(raw).hexdigest()[:12])
