"""Build the registered nine-port stock from the actual earlier affine routing pages."""
import argparse
import hashlib
import importlib.util
import itertools
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def balanced_supply(keys_per_observed_value, denominator, extra_bits):
    available=keys_per_observed_value*2**extra_bits
    return F(denominator*(available//denominator),available)


def naive_two_returns(rows, n, cold_first):
    hits=0
    both=0
    for first,second in itertools.product(range(n), repeat=2):
        next_index=cold_first if first==second else second
        hits+=int(rows[:,next_index].sum())
        both+=int((rows[:,first]*rows[:,next_index]).sum())
    divisor=len(rows)*n*n
    return {"second":str(F(hits,divisor)),"both":str(F(both,divisor))}


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    spec=importlib.util.spec_from_file_location("old_stock_1876",HERE/cfg["stock_program"])
    stock_work=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stock_work)
    dim=json.loads((HERE/cfg["stock_parameters"]).read_bytes())["dimension"]
    stock,normal=stock_work.orbit(dim)
    N=cfg["paid_stock_size"]
    K=cfg["paid_stock_quanta"]
    assert stock.shape==(N*(N-1),N) and np.all(stock.sum(axis=1)==K)
    hot=cfg["target_hot_positions"]
    cold=cfg["target_cold_positions"]
    target_addresses=hot+cold
    chosen=(stock[:,hot].sum(axis=1)==2)&(stock[:,cold].sum(axis=1)==1)
    old=stock[chosen]
    words=list(itertools.product(itertools.combinations(hot,2),cold))
    counts=[0]*len(words)
    max_swaps=0
    accepted=len(stock)//len(words)*len(words)
    for j in range(accepted):
        row=stock[j].copy()
        pair,c=words[j%len(words)]
        output=set(pair)|{c}
        wrong=[i for i in target_addresses if row[i]!=int(i in output)]
        exterior=list(range(len(target_addresses),N))
        for i in wrong:
            partner=next(k for k in exterior if row[k]==int(i in output))
            exterior.remove(partner)
            row[i],row[partner]=row[partner],row[i]
        assert np.array_equal(row[target_addresses],[int(i in output) for i in target_addresses])
        assert row.sum()==K and normal[j]==j//N+1
        counts[j%len(words)]+=1
        max_swaps=max(max_swaps,len(wrong))
    assert len(set(counts))==1
    partial=40*512*9
    old_inputs=json.loads((HERE/cfg["source_readout"]).read_bytes())
    full=40*2*(sum(old_inputs["route_counts"].values())*old_inputs["address_count"])**2
    profiles={}
    for name,size in (("page_hidden",len(stock)),("normal_visible",N),("hole_visible",N-1),("full_page_visible",1)):
        options={}
        for task,den in (("uniform_material",40),("flag_local_pair_addresses",partial),("complete_two_pages",full)):
            bits=0
            while size*2**bits<den:
                bits+=1
            options[task]={"minimum_fresh_fair_bits_for_positive_exact_yield":bits,
                           "yield_at_that_budget":str(balanced_supply(size,den,bits)),
                           "zero_fresh_bit_yield":str(balanced_supply(size,den,0))}
        profiles[name]=options
    return {"actual_old_pages":len(stock), "direct_selection_without_rerouting":{
                "acceptance":str(F(len(old),len(stock))),"accepted_pages":len(old),
                "nine_marginals":[str(F(int(n),len(old))) for n in old[:,target_addresses].sum(axis=0)],
                "named_X1":naive_two_returns(old,1,cold[0]),"named_X3":naive_two_returns(old,3,cold[0])},
            "directed_supply":{"accepted_pages":accepted,"pages_per_word":counts[0],
                "largest_number_of_disjoint_interior_exterior_swaps_needed_by_code":max_swaps,
                "remaining_charge_outside_target":K-3},
            "coarse_joint_denominator":partial,"full_joint_denominator":full,"resource_profiles":profiles}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    checking=cli.parse_args().check
    raw=(json.dumps(calculate(),indent=2)+"\n").encode()
    result=HERE/"results.json"
    if checking or result.exists():
        if result.read_bytes()!=raw:
            raise ValueError("Paid stock or program extraction changed")
    else:
        with result.open("xb") as out:
            out.write(raw)
    print("2395",hashlib.sha256(raw).hexdigest()[:12])
