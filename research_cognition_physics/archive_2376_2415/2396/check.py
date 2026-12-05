"""Finite paid stock, optimal finite-page error, and variable-length exact thermal supply."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path

HERE=Path(__file__).resolve().parent


def thermal_word_classes(hot,cold):
    # Denominator 5^hot * 4^cold. Multiplicity is the number of named words in a class.
    return [(2**k*3**(hot-k+cold-l), math.comb(hot,k)*math.comb(cold,l))
            for k in range(hot+1) for l in range(cold+1)]


def optimal_tv(types, denominator, pages):
    allocated=0
    groups=[]
    for weight,count in types:
        whole,remainder=divmod(pages*weight,denominator)
        allocated+=whole*count
        groups.append((remainder,count))
    remaining=pages-allocated
    deficit=0
    for remainder,count in sorted(groups,reverse=True):
        raised=min(remaining,count)
        deficit+=remainder*(count-raised)
        remaining-=raised
    assert remaining==0
    return F(deficit,denominator*pages)


def expected_extra_bit_bound(types, denominator, previous_pages):
    # At depth j only two boundary cells of relative width 1/(M*2^j*p) can straddle.
    bounds=F(0)
    for weight,count in types:
        p=F(weight,denominator)
        unresolved=F(2,previous_pages)/p
        total=0
        while unresolved>1:
            total+=1
            unresolved/=2
        bounds+=count*p*(total+2*unresolved)
    return bounds


def profile(types,den,initial,thresholds):
    assert sum(k*v for k,v in types)==den
    assert math.gcd(*(k for k,v in types))==1
    exact_bits=0
    while initial*2**exact_bits<den:
        exact_bits+=1
    page_count=initial<<exact_bits
    entropy=sum(m*(w/den)*math.log2(den/w) for w,m in types)
    trials={}
    for target in thresholds:
        budget=0
        while optimal_tv(types,den,initial<<budget)>target:
            budget+=1
        at=optimal_tv(types,den,initial<<budget)
        before=optimal_tv(types,den,initial<<(budget-1)) if budget else None
        trials[str(target)]={"extra_fixed_bits":budget,"TV":round(float(at),10),
                             "TV_one_fewer":round(float(before),10) if before is not None else None}
    return {"denominator":str(den),"fixed_bits_first_nonzero_exact_yield":exact_bits,
            "max_exact_yield_at_this_budget":round((page_count//den)*den/page_count,10),
            "fixed_bits_no_rejection_optimal_approximation":trials,
            "entropy_bits":round(entropy,9),
            "expected_extra_bits_exact_no_deadline_lower":round(max(0,entropy-math.log2(initial)),9),
            "expected_extra_bits_exact_no_deadline_upper":round(float(expected_extra_bit_bound(types,den,initial)),9)}


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    seed=json.loads((HERE/cfg["ancestor"]).read_bytes())["known_stock"]
    old=json.loads((HERE/cfg["protocol"]).read_bytes())
    frozen=json.loads((HERE/cfg["probe_initials"]).read_bytes())
    n,t=old["site_count"],old["tick_count"]
    hot=n+t
    cold=n+3*t
    assert (hot,cold)==(12,28) and hot+cold+2==frozen["finite_gap_carriers_including_weights"]
    spare=seed["N"]-(hot+cold+2)
    return_energy=[seed["K"]-1-k for k in range(hot+cold+1)]
    assert min(return_energy)>=0 and max(return_energy)<=spare
    types=thermal_word_classes(hot,cold)
    den=5**hot*4**cold
    per_tick=sum(old["route_counts"].values())*old["address_count"]
    control_words=2*per_tick**t
    tolerances=[F(x) for x in cfg["total_variation_targets"]]
    pages=seed["distinct_ready_material_masks"]
    # Cross-check the allocation lemma against exhaustive distributions for an asymmetric tiny law.
    for count in range(1,12):
        target=[F(1,6),F(2,6),F(3,6)]
        brute=min(sum(abs(F(v,count)-p) for v,p in zip((a,b,count-a-b),target))/2
                  for a in range(count+1) for b in range(count-a+1))
        assert brute==optimal_tv([(1,1),(2,1),(3,1)],6,count)
    return {"hot_slots":hot, "cold_slots":cold, "spare_slots":spare,
            "spare_charge_range":[min(return_energy),max(return_energy)],
            "paid_seed_pages":pages,
            "materials_only":profile(types,den,pages,tolerances),
            "all_named_classical_controls_and_materials":profile(
                [(w,m*control_words) for w,m in types],den*control_words,pages,tolerances)}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    checking=cli.parse_args().check
    raw=(json.dumps(calculate(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if checking or path.exists():
        if path.read_bytes()!=raw:
            raise ValueError("Paid full-run preparation replay differs")
    else:
        with path.open("xb") as out:
            out.write(raw)
    print("2396",hashlib.sha256(raw).hexdigest()[:12])
