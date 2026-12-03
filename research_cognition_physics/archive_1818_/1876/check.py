"""Short-seed, three-address thermal reference and actual finite exchange checks."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def hyperword(n,k,r,j):
    return Fraction(math.comb(n-r,k-j),math.comb(n,k)) if 0<=k-j<=n-r else Fraction(0)


def local_tv(n,k,r,p):
    return sum(math.comb(r,j)*abs(float(hyperword(n,k,r,j))-p**j*(1-p)**(r-j))
               for j in range(r+1))/2


def orbit(dim):
    n=2**dim
    parity=np.array([i.bit_count()%2 for i in range(n)],dtype=np.uint8)
    sites=np.arange(n)
    # All rows have an equally likely (normal,hole). No independent Gibbs bits.
    pop=np.empty(((n-1)*n,n),dtype=np.uint8)
    normals=np.repeat(np.arange(1,n),n)
    for a in range(1,n):
        row=(parity[a&(sites[:,None]^sites[None,:])]==0).astype(np.uint8)
        np.fill_diagonal(row,0)
        pop[(a-1)*n:a*n]=row
    assert np.all(pop.sum(axis=1)==n//2-1)
    assert len(set(bytes(row) for row in np.packbits(pop,axis=1)))==len(pop)
    return pop,normals


def word_counts(pop,sites):
    values=pop[:,sites]@np.array([1<<i for i in range(len(sites))],dtype=np.int64)
    return np.bincount(values,minlength=1<<len(sites))


def test_local(pop,sites):
    n=pop.shape[1]
    for key, freq in enumerate(word_counts(pop,sites)):
        assert Fraction(int(freq),len(pop)) == hyperword(n,n//2-1,len(sites),key.bit_count())


def routing_check(dim):
    # Odd and even phases on a material path; carry the actual occupied bits.
    n=2**dim
    old=np.array([int(i%2==0 and i!=0) for i in range(n)])
    worst=0
    for a,h in [(1,0),(n-1,n-2),(n//2-1,5)]:
        pivot=(a&-a).bit_length()-1
        destination=[]
        for source in range(n):
            word=source
            if ((source>>pivot)^source)&1:
                word^=(1<<pivot)|1
            if ((word & (a^(1<<pivot))).bit_count()%2):
                word^=1<<pivot
            destination.append(word^h)
        targets=destination[:]
        values=old.copy()
        count=0
        for phase in range(n):
            for i in range(phase%2,n-1,2):
                if targets[i]>targets[i+1]:
                    targets[i],targets[i+1]=targets[i+1],targets[i]
                    values[i],values[i+1]=values[i+1],values[i]
                    count+=1
        assert targets==list(range(n))
        assert all(values[x]==int(((x^h)&a).bit_count()%2==0 and x!=h) for x in range(n))
        worst=max(worst,count)
    return worst


def calculate():
    cfg=read("inputs.json")
    d=cfg["dimension"]
    pop,normal=orbit(d)
    n=2**d
    k=n//2-1
    p=k/n
    little,_=orbit(cfg["finite_test_dimension"])
    for r in [1,2,3]:
        for sites in itertools.combinations(range(little.shape[1]),r):
            test_local(little,sites)
        test_local(pop,list(range(r)))
    plane=[0,1,2,3]
    odd=(pop[:,plane].sum(axis=1)%2).mean()
    assert math.isclose(odd,4/n)
    uniform_odd=sum(math.comb(4,j)*float(hyperword(n,k,4,j)) for j in (1,3))
    pair=word_counts(pop,[0,1])
    hidden=word_counts(pop[(normal&1)==1],[0,1])
    known=word_counts(pop[(normal&1)==0],[0,1])
    successive={}
    for old,receipt in [(0,"one_rung_gained"),(1,"zero_gain")]:
        after=pop[pop[:,0]==old]
        readpair=word_counts(after,[1,2])
        remain=n-1
        ones=k-old
        expected=Fraction(ones*(ones-1),(remain-ones)*(remain-ones-1))
        assert Fraction(int(readpair[3]),int(readpair[0]))==expected
        successive[receipt]={"conditional_next_one_probability":ones/remain,
                             "conditional_next_two_line_odds":float(expected)}
    gapdata=read(cfg["gap_and_meter"])["local_thermometer"]
    gap=gapdata["gap_KG"]
    eff=gapdata["gate_transfer"]
    assert hidden[3]==0 and hidden[0]>0
    gate=read(cfg["weak_swap"])["detuned"]["pi_over_2g_optional_1863_geom_time"]
    source=read(cfg["paid_source"])["source"]
    rate=source["P_paid_X_per_original_parent_trial"]
    raw=cfg["raw_stock_limit"]
    stock_fail=sum(math.comb(raw,j)*rate**j*(1-rate)**(raw-j) for j in range(k))
    tries=cfg["normal_rejection_attempts"]
    repair=cfg["ancestor_repair_bits"]
    general=cfg["general_address_example"]
    n2=general["N"]
    s=general["reserved_slots"]
    p_target=read("../1866/results.json")["p"]
    k2=round(n2*p_target)
    qidx=general["trials_per_uniform_index"]
    log_success=sum(math.log1p(-(1-(n2-j)/2**((n2-j-1).bit_length()))**qidx)
                    for j in range(s))
    example_orbit=n*(n-1)
    return {"known_stock":{"N":n,"K":k,"p":p,"effective_beta_per_KG":math.log((1-p)/p)/gap,
        "mean_raw_trials_to_stock":k/rate,"raw_stock_failure_at_cap":stock_fail,
        "same_paid_KG":k*gap,"maximum_seed_births_with_repair":d*(tries+1)+repair,
        "seed_accept_given_stock":(1-n**(-tries))*(1-2**(-repair)),
        "mean_raw_bits_for_normal_and_hole_untruncated":d*(1+1/(1-1/n)),
        "distinct_ready_material_masks":example_orbit,"mask_entropy_bits":math.log2(example_orbit),
        "uniform_slice_entropy_bits":math.log2(math.comb(n,k)),
        "uniform_slice_mass_of_orbit":example_orbit/math.comb(n,k),
        "max_parallel_adjacent_layers":n,"max_serial_adjacent_swaps":n*(n-1)//2,
        "checks_example_swaps_max":routing_check(d),"exchange_time_for_n_layers":n*gate},
        "unrevealed":{"TV_vs_own_product_for_1_2_3":[local_tv(n,k,i,p) for i in (1,2,3)],
            "U2_over_D2":float(pair[3]/pair[0]),"U1_over_D1":p/(1-p),
            "U2_per_ready":eff**2*pair[3]/len(pop),"D2_per_ready":eff**2*pair[0]/len(pop),
            "bath_gain_if_one_more_paid_rung_KG":gap*(1-p),
            "two_spectrum_after_measuring_receipt_at_first_untouched_slot":successive,
            "four_plane_odd":odd,"four_plane_odd_uniform_slice":uniform_odd,
            "four_plane_odd_product":(1-(1-2*p)**4)/2},
        "disclosed_one_bit":{"Pr_opposite":len(pop[(normal&1)==1])/len(pop),
            "given_opposite_pair_00_10_01_11":(hidden/hidden.sum()).tolist(),
            "given_parallel_pair_00_10_01_11":(known/known.sum()).tolist(),
            "unchanged_single_slot_excited_probability":p,"second_line_odds_when_opposite":float(hidden[3]/hidden[0])},
        "reserved_register_example":{"N":n2,"K":k2,"s":s,"original_p_target":p_target,
            "TV_vs_own_product":local_tv(n2,k2,s,k2/n2),
            "TV_vs_original_p":local_tv(n2,k2,s,p_target),
            "collision_bound_plus_population_error":1-math.prod(1-i/n2 for i in range(s))+s*abs(k2/n2-p_target),
            "sample_abort_bound":s*2.**(-qidx),"sample_abort_before_repair":-math.expm1(log_success),
            "max_local_exchange_layers_serial":s*(2*n2-3),
            "max_births_until_restore":s*qidx*(n2-1).bit_length()+repair}}


def normalise(x):
    if isinstance(x,float):
        return float(f"{x:.12g}")
    if isinstance(x,list):
        return [normalise(v) for v in x]
    if isinstance(x,dict):
        return {k:normalise(v) for k,v in x.items()}
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=normalise(calculate())
    encoded=json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    if args.check:
        assert result==read("results.json"),"stored results differ"
    else:
        (HERE/"results.json").write_text(encoded,encoding="utf-8")
    print("1876 verified",hashlib.sha256(encoded.encode()).hexdigest()[:12])
