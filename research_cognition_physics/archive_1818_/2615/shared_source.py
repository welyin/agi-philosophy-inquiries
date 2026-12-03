"""Full energy-tagged histories from a common preparation, including a control with identical local thermograms."""
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
import argparse
import hashlib
import json
import math


def solve():
    data=json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8"))
    ratios=data["affine_forward_backward_odds"]
    rates=list(map(Fraction,data["exchange_probabilities"]))
    states=list(product(((0,0),(0,1),(1,0),(1,1)),repeat=3))
    local=[]
    a=Fraction(data["hot_excitation_odds"])
    for ratio in ratios:
        b=a/ratio
        local.append({(i,j):a**i*b**j/((1+a)*(1+b)) for i,j in product((0,1),repeat=2)})
    single_active=[table[0,1]+table[1,0] for table in local]
    base={s:math.prod(l[p] for l,p in zip(local,s)) for s in states}
    good={}
    for s,p in base.items():
        centered=[int(sum(x)==1)-r for x,r in zip(s,single_active)]
        good[s]=p*(1+centered[0]*centered[1])
    bad=good.copy()
    square=[((1-i,i),(1-j,j),(0,0)) for i,j in product((0,1),repeat=2)]
    step=min(good[s] for s in square)/2
    for s in square:
        bad[s]+=step*(-1)**(s[0][1]+s[1][1])
    for model in (base,good,bad):
        assert min(model.values())>0 and sum(model.values())==1
        for k in range(3):
            for state,p in local[k].items():
                assert sum(prob for s,prob in model.items() if s[k]==state)==p

    def all_histories(model):
        histories={}
        for s,p in model.items():
            outgoing={s:Fraction(1)}
            for j,rate in enumerate(rates):
                after=defaultdict(Fraction)
                for k,prob in outgoing.items():
                    nxt=k[:j]+(k[j][::-1],)+k[j+1:]
                    after[k]+=prob*(1-rate)
                    after[nxt]+=prob*rate
                outgoing=after
            for e,prob in outgoing.items():
                histories[s,e]=p*prob
        return histories

    def inspect(model):
        histories=all_histories(model)
        measured=defaultdict(Fraction)
        allowed={}
        both=Fraction(0); first=Fraction(0); second=Fraction(0)
        for (s,e),p in histories.items():
            q=tuple(b[1]-a[1] for a,b in zip(s,e))
            key=(sum(q),sum(a*b for a,b in zip(data["weights"],q)))
            measured[key]+=p
            odds=p/histories[e,s]
            allowed.setdefault(q,set()).add(odds)
            first+=abs(q[0])*p; second+=abs(q[1])*p; both+=abs(q[0]*q[1])*p
        full=sum(float(p)*math.log(float(p/histories[e,s])) for (s,e),p in histories.items())
        coarse=sum(float(p)*math.log(float(p/measured[-q,-m])) for (q,m),p in measured.items())
        return {"active_contact_covariance":str(both-first*second),
                "first_only_forward_reverse_ratios":sorted(map(str,allowed[1,0,0])),
                "mean_entropy_hidden_by_two_totals":round(full-coarse,10),
                "all_microscopic_ratios_match_thermal":
                    all(odds=={math.prod(Fraction(r)**v for r,v in zip(ratios,q))}
                        for q,odds in allowed.items())}
    baseline,compatible,incompatible=map(inspect,(base,good,bad))
    assert baseline["active_contact_covariance"]=="0"
    assert Fraction(compatible["active_contact_covariance"])>0 and compatible["all_microscopic_ratios_match_thermal"]
    assert not incompatible["all_microscopic_ratios_match_thermal"]
    assert compatible["mean_entropy_hidden_by_two_totals"]==0 and incompatible["mean_entropy_hidden_by_two_totals"]>0
    return {"base":baseline,"sector_correlated":compatible,"orientation_correlated":incompatible,
            "joint_preparation_count":len(base),"unchanged_two_port_marginals":3,
            "orientation_probability_contrast":str(step)}


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--check",action="store_true")
    checking=args.parse_args().check
    out=solve()
    target=Path(__file__).with_name("shared_source_results.json")
    if checking:
        assert json.loads(target.read_text(encoding="utf-8"))==out
    else:
        target.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print("PASS",hashlib.sha256(json.dumps(out,sort_keys=True).encode()).hexdigest()[:12])
