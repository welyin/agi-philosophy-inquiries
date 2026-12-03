"""Recover a signed colour cocharacter from one gauge-invariant angular spectrum."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from itertools import combinations_with_replacement, product
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))


def positive_spectrum(weights, cutoff):
    """Degeneracy per positive Dirac eigenvalue; keys are its squared dimensionless value."""
    out=Counter()
    for n in weights:
        k=abs(n)
        for t in range(1,math.isqrt(cutoff)+1):
            level=t*(t+k)
            if level<=cutoff:
                out[level]+=2*t+k
    return out


def reconstruct_unsigned(counts, zero_count, rank):
    hist=[]
    for k in range(zero_count+1):
        level=k+1
        total=counts.get(level,0)
        for t in range(2,math.isqrt(level)+1):
            if level % t == 0:
                smaller=level//t-t
                total-=(2*t+smaller)*hist[smaller]
        count,rem=divmod(total,k+2)
        if rem or count<0:
            raise ValueError("inconsistent mode counts")
        hist.append(count)
    assert sum(hist)==rank and sum(k*n for k,n in enumerate(hist))==zero_count
    return tuple(k for k,count in enumerate(hist) for _ in range(count))


def signs(unsigned,total):
    return sorted({tuple(sorted(s*k for s,k in zip(ss,unsigned))) for ss in
                   product((-1,1),repeat=len(unsigned)) if sum(s*k for s,k in zip(ss,unsigned))==total})


def signed_from_even_moments(weights):
    first=sum(weights)
    squared=sum(k*k for k in weights)
    fourth=sum(k**4 for k in weights)
    second=Fraction(first**2-squared,2)
    third=Fraction(fourth-first**4+4*first**2*second-2*second**2,4*first)
    assert all(k**3-first*k*k+second*k-third==0 for k in weights)
    return [str(v) for v in (first,second,third)]


def report():
    magnetic=CFG["electron_magnetic_winding"]
    examples=[]
    gain=CFG["relative_channel_gain_error"]
    for down in CFG["down_weights"]:
        assert sum(down)==-magnetic
        up=[k+magnetic for k in down]
        h=[Fraction(n)+Fraction(magnetic,3) for n in down]
        zero=sum(abs(k) for k in down)
        spec=positive_spectrum(down,zero+1)
        u=reconstruct_unsigned(spec,zero,3)
        assert signs(u,-magnetic)==[tuple(down)]
        rate=Fraction(spec[1],zero)
        binding_energy=sum(x*x for x in h)
        examples.append({"down":down,"h":[str(x) for x in h],"up":up,
            "down_zero":zero,"up_zero":sum(abs(k) for k in up),
            "first_nonzero_band_down":spec[1],"first_band_up":positive_spectrum(up,1)[1],
            "quadratic_colour_weight":str(binding_energy),"first_to_zero":str(rate),
            "first_to_zero_gain_interval":[round(float(rate)*(1-gain)/(1+gain),8),
                                          round(float(rate)*(1+gain)/(1-gain),8)],
            "symmetric_polynomial_coefficients":signed_from_even_moments(down)})
    tested=0
    bound=CFG["enumeration_absolute_bound"]
    for weights in combinations_with_replacement(range(-bound,bound+1),3):
        total=sum(weights)
        if not total:
            continue
        z=sum(map(abs,weights))
        u=reconstruct_unsigned(positive_spectrum(weights,z+1),z,3)
        assert signs(u,total)==[weights]
        signed_from_even_moments(weights)
        tested+=1
    assert len(signs((1,2,3),0))==2 and len(signs((1,2,3,4),-4))==2
    rel=CFG["relative_frequency_error"]
    absolute=CFG["absolute_frequency_error"]
    lim=(1+rel+absolute,(1-rel)*math.sqrt(2)-absolute)
    assert lim[0]<1.2<lim[1]
    allowed={str(m):[d for d in CFG["candidate_quotient_orders"] if m%(6//d)==0]
             for m in (1,2,3,6)}
    hidden_a=(-10,-13,21)
    hidden_b=(-11,-12,21)
    assert sum(hidden_a)==sum(hidden_b)==-2
    assert sum(map(abs,hidden_a))==sum(map(abs,hidden_b))==44
    assert positive_spectrum(hidden_a,10)==positive_spectrum(hidden_b,10)=={}
    return {"round":2551,"examples":examples,"quotients_by_m":allowed,
            "triples_checked":tested,"largest_absolute_weight_checked":bound,
            "zero_trace_competitors":[list(v) for v in signs((1,2,3),0)],
            "rank_four_competitors":[list(v) for v in signs((1,2,3,4),-4)],
            "first_line_upper_and_second_lower":[round(x,9) for x in lim],
            "finite_blind_pair":{"down":[list(hidden_a),list(hidden_b)],"zero":44,
                                 "empty_positive_squared_spectrum_through":10}}


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    output=ROOT/"results.json"
    txt=json.dumps(report(),indent=2,sort_keys=True)+"\n"
    if arg.parse_args().check:
        if output.read_text(encoding="utf-8")!=txt:
            raise SystemExit("2551 results changed")
    else:
        output.write_text(txt,encoding="utf-8")
    print("2551 main",hashlib.sha256(txt.encode()).hexdigest()[:12])
