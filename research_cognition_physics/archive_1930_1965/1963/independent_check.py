"""Two stopping experiments on independently delivered 1960 relation bits."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def h(p):
    return -p*math.log(p)-(1-p)*math.log1p(-p)


def bounded_flag(p):
    # Sum the failure probability, whose tail decays geometrically in the interior.
    return 1-sum((p**k+(1-p)**k)/(k*(k-1)) for k in range(2,1200))


def cap(p, limit):
    # Exact sequential law: at least two records, then stop on discord or a 1/k coin.
    alive = {True:p,False:1-p}
    positive = 0.
    for k in range(2,limit+1):
        for first in alive:
            again = p if first else 1-p
            positive += alive[first]*(1-again)
            alive[first] *= again*(k-1)/k
    return positive


def harmonic_case(p):
    mr, second, cost = 0., 0., 0.
    for first in (p,1-p):
        harmonic = 0.
        for k in range(1200):
            prob = first*first*(1-first)**k
            mr += prob*harmonic
            second += prob*harmonic**2
            cost += prob*(k+2)
            harmonic += 1/(k+1)
    assert abs(mr-h(p))<2e-13 and abs(cost-3)<2e-12
    return second-mr**2


def sample(p):
    measure = bounded_flag(p)
    assert abs(measure-h(p))<2e-15
    used = 1+sum((p**k+(1-p)**k)/k for k in range(1,1200))
    assert abs(used-(1-math.log(p*(1-p))))<2e-14
    decisions = -p*math.log1p(-p)-(1-p)*math.log(p)
    return dict(p=p,bounded_entropy_flag=measure,flag_variance=measure*(1-measure),
                mean_heat_samples=used,mean_early_stop_coin_decisions=decisions,
                mean_fair_birth_bits_ceiling=2*decisions,
                cap_at_8_bias=measure-cap(p,8),
                cap_at_16_bias=measure-cap(p,16),
                cap_at_16_unfinished=(p**16+(1-p)**16)/16,
                harmonic_variance=harmonic_case(p))


def compute():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    old=json.loads((HERE/"../1960/results.json").read_bytes())
    def pop(a):
        b=cfg["population_B"]
        return .25+.75*a*(1-b)-.25*(1-a)*b
    p0=pop(cfg["operating_excitation_A"])
    assert abs(p0-.25)<1e-14
    old_p=next(v["left_relative_occupation"] for v in old["cases"].values()
               if abs(v["left_relative_occupation"]-41/112)<1e-9)
    assert abs(old_p-pop(2/7))<1e-10
    qs=[3/16,13/16]
    all_high=0.
    all_low=0.
    ahigh=0.
    raw=list(itertools.product(range(10),repeat=3))
    for xyz in raw:
        bits=[int(a==0) for a in (*xyz,(-sum(xyz))%10)]
        ahigh+=math.prod(bits)/len(raw)
        all_high+=math.prod(qs[v] for v in bits)/len(raw)
        all_low+=math.prod(1-qs[v] for v in bits)/len(raw)
    extra=(5/8)**4*(ahigh-.1**4)
    assert abs(all_high-p0**4-extra)<3e-15
    assert abs(all_low-(1-p0)**4-extra)<2e-14
    difference=extra*sum((p0**(n-4)+(1-p0)**(n-4))/(n*(n-1)) for n in range(4,1200))
    return dict(nearby_windows=[sample(pop(a)) for a in cfg["lower_upper_excitation_A"]],
                operating_point=sample(p0),original_hot_supply=sample(pop(2/7)),
                same_physical_bit_repeated=dict(exact_heat_flag=0,target_iid_flag=h(p0)),
                triplewise_independent_thermal_inputs=dict(
                    A_all_four_high=ahigh,relation_all_four_high=all_high,
                    relation_all_four_low=all_low,connected_fourth_moment=extra,
                    bounded_entropy_flag=h(p0)-difference,flag_deficit=difference,
                    cap_four_deficit=2*extra/3))


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    return round(x,12) or 0.


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    wire=(json.dumps(clean(compute()),indent=2)+"\n").encode()
    dest=HERE/"independent_results.json"
    if args.check:
        assert wire==dest.read_bytes(),"Independent result changed"
    else:
        dest.write_bytes(wire)
    print("1963 independent verified",hashlib.sha256(wire).hexdigest()[:12])
