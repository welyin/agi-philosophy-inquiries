"""Repeated physical routes, addressed heat probes, and exact stopping before a fresh successor."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path


HERE=Path(__file__).resolve().parent


def guess(m,x):
    if x==1:
        return 1/m
    return -math.expm1(m*math.log1p(-x))/(m*x)


def moments(m,x):
    if x==1:
        return math.log2(m),0 if m>1 else 1
    h=sum(math.comb(m-1,k)*x**k*(1-x)**(m-1-k)*math.log2(k+1)
          for k in range(m))
    return h,(1-x)**(m-1)


def direct(n,l,p):
    # Construct the subnormalized output probability for each possible
    # true-address and each complete list of publicly readable thermal records.
    joint=defaultdict(lambda:[0.]*n)
    for j in range(n):
        for masks in itertools.product(range(2**n),repeat=l):
            if all(z & (1<<j) for z in masks):
                ones=sum(z.bit_count()-1 for z in masks)
                joint[masks][j]=p**ones*(1-p)**(l*(n-1)-ones)/n
    maximum=sum(max(row) for row in joint.values())
    assert abs(sum(sum(row) for row in joint.values())-1)<1e-12
    for row in joint.values():
        nonzero=[v for v in row if v>0]
        assert max(nonzero)-min(nonzero)<1e-13
    return maximum


def clean(d):
    if isinstance(d,dict):
        return {k:clean(v) for k,v in d.items()}
    if isinstance(d,list):
        return [clean(v) for v in d]
    if isinstance(d,int):
        return d
    return float(format(float(d),".13g"))


def run():
    old=json.loads((HERE/"../1866/results.json").read_bytes())
    n=old["primary"]["size"]
    p=old["p"]
    theta=.1
    fixed=[]
    for l in [0,1,2,4,6,8,10,12,16]:
        x=p**l
        ans,unique=moments(n,x)
        correct=guess(n,x)
        fixed.append(dict(observed_paid_calibration_batches=l,unambiguous=unique,
             no_message_success=correct,conditional_bits_for_the_shared_address=ans,
             one_message_bit_success=guess(n//2,x),three_message_bits_success=guess(n//8,x),
             untouched_next_W_full=p+(1-p)*correct))
    for l in (1,2,3):
        assert abs(direct(3,l,p)-guess(3,p**l))<2e-12
    # Equal-sized fibers maximize success; check all binary partitions at N=8.
    for x in [p,p**4,.9]:
        for a in range(1,8):
            mixture=(a*guess(a,x)+(8-a)*guess(8-a,x))/8
            assert mixture<=guess(4,x)+1e-12
    def ambiguous_after(l):
        return 1. if l==0 else -math.expm1((n-1)*math.log1p(-p**l))
    cap=100
    expectation=sum(ambiguous_after(l) for l in range(cap))
    tail=(n-1)*p**cap/(1-p)
    assert tail<1e-24
    l95=next(l for l in range(cap) if ambiguous_after(l)<=.05)
    l99=next(l for l in range(cap) if ambiguous_after(l)<=.01)
    h1,_=moments(n,p)
    close_blind=old["primary"]["single_named_cell_swap_restore"]
    assert abs(close_blind-p-(1-p)/n)<1e-12
    assert abs(h1*math.log(2)-old["primary"]["address_given_depot_nats"])<1e-10
    return clean(dict(n=n,p=p,fixed=fixed,stopping=dict(mean_paid_calibration_batches=expectation,
           truncation_remainder_upper=tail,minimum_batches_for_95pct_certified=l95,
           minimum_batches_for_99pct_certified=l99,
           mean_44_parent_pairs_for_payment_only=expectation/old["named_store"]["prob_paid_given_44"],
           mean_44_parent_pairs_for_calibration_depots=expectation*old["named_store"]["mean_44_sources_for_depot"]),
           independent_new_address=dict(future_id_success=1/n,held_out_W_full=close_blind,
                                  conditional_bits_per_batch=h1),
           hidden_shared_original_thermal_pattern=dict(mixture_probability=theta,
                 forever_ambiguous=theta*(1-(1-p)**(n-1)),
                 asymptotic_best_id_success=1-theta*(1-guess(n,p)),
                 fully_frozen_id_success=guess(n,p)),
           two_batch_named_overlap=dict(shared_address=1+(n-1)*p*p,
             fresh_address=n*(p+(1-p)/n)**2,
             shared_address_and_frozen_bath=1+(n-1)*p),
           constant_address_and_fresh_depots_energy_counts_covariance=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    opt=cli.parse_args()
    out=run()
    path=HERE/"independent_results.json"
    if opt.check:
        if out!=json.loads(path.read_bytes()):
            raise ValueError("1868 calibration-depot or history numbers changed")
        print("1868 independent PASS",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
