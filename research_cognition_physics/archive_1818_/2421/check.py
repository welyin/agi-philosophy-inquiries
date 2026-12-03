"""Labelled inventory, the reusable carrier and the two subsequent receipts."""

import argparse
from collections import Counter
from fractions import Fraction as F
import hashlib
from itertools import combinations, product
import json
from math import comb, gcd
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def transfer(source, receiver, carrier, sign):
    source, carrier = carrier, source
    phase = 1
    if sign:
        if sign < 0 and (carrier ^ receiver) & 2:
            phase = -1
        carrier, receiver = receiver, carrier
    source, carrier = carrier, source
    return source, receiver, carrier, phase


def verify_circuit():
    columns = 0
    for sign in (0,1,-1):
        for c0,s1,t1,s2,t2 in product(range(4),repeat=5):
            x,y,c1,p1=transfer(s1,t1,c0,sign)
            z,w,c2,p2=transfer(s2,t2,c1,sign)
            assert c0==c1==c2
            exp_dest=(t1,s1,t2,s2) if sign else (s1,t1,s2,t2)
            assert (x,y,z,w)==exp_dest
            exponent=sum(bool(reg&2) for reg in (s1,t1,s2,t2)) if sign<0 else 0
            assert p1*p2 == (-1)**exponent
            columns+=1
    # After a one-excitation outcome, the two rails have equal amplitude
    # and their reference has matching addresses. Check both Bell readouts.
    projections={}
    for sign in (-1,1):
        v=[transfer(s,0,3,sign)[-1] for s in (1,2)]
        projections[str(sign)]=[F((v[0]+v[1])**2,4),F((v[0]-v[1])**2,4)]
    assert projections["1"]==[1,0] and projections["-1"]==[0,1]
    return columns,{key:list(map(str,val)) for key,val in projections.items()}


def named_source_counts(n, pairs):
    # Enumerate actual placements; independently compare to the disjoint-pair law.
    counted=Counter()
    for occupied in combinations(range(16),n):
        bits=set(occupied)
        k,l=(len(bits.intersection(pair)) for pair in pairs)
        counted[k,l]+=1
    formula={}
    for k,l in product(range(3),repeat=2):
        if 0<=n-k-l<=12:
            formula[k,l]=comb(2,k)*comb(2,l)*comb(12,n-k-l)
    assert dict(counted)==formula
    return counted


def solve():
    data=read(HERE/"inputs.json")
    old=read(HERE/data["mechanics_inputs"])
    measured=read(HERE/data["mechanics_results"])
    inventory=read(HERE/data["bank_and_color_inputs"])
    shape=read(HERE/data["shape_and_flux_results"])["models"][old["spectrum"]]
    assert (inventory["total_quanta"], inventory["reservoir_sites"])==(6,16)
    pairs=data["source_rail_pairs"]
    assert all(len(p)==2 for p in pairs) and len(set(sum(pairs,[])))==4
    copies={int(m):k for m,k in inventory["flux_multiplicities"][old["spectrum"]].items()}
    slopes={int(m):int(F(f)) for m,f in old["slope_by_octet_energy"].items()}
    four=measured["microstates_by_measured_force_in_units_minus_zero_plus"]["four"]
    six=measured["microstates_by_measured_force_in_units_minus_zero_plus"]["six"]
    rows={str(f):Counter() for f in (-1,0,1)}
    rows["0"][0,0]=six[1]
    replaced=F(0)
    trained=Counter()
    for m,d in copies.items():
        n4=6-2-m
        f=slopes[m]
        freq4=four[1+f]
        assert freq4==d*comb(16,n4)
        for n, mult in ((n4,2),(n4-1,4)):
            words=named_source_counts(n,pairs)
            for (k,l), count in words.items():
                rows[str(f)][k,l]+=mult*d*count
            p1=F(sum(c for (k,_),c in words.items() if k==1),comb(16,n))
            p11=F(words[1,1],comb(16,n))
            weight=F(freq4*mult*comb(16,n),comb(16,n4))
            trained[f,1]+=weight*p1
            trained[f,2]+=weight*p11
            if f==-1:
                replaced+=weight*p1**2
    assert [sum(rows[str(f)].values()) for f in (-1,0,1)]==six
    start=shape["six_total"]
    assert sum(six)==start
    summary={}
    for f in (-1,1):
        row=rows[str(f)]
        single=sum(c for (k,_),c in row.items() if k==1)
        assert (single,row[1,1])==(trained[f,1],trained[f,2])
        summary[str(f)]={"first_one":single,"both_one":row[1,1],
                         "second_one_given_first_one":str(F(row[1,1],single)),
                         "kick_to_right":str(f*F(old["pulse_time"]))}
    assert (summary["1"]["first_one"], summary["-1"]["first_one"])==(1428,420)
    assert (summary["1"]["both_one"],summary["-1"]["both_one"])==(336,0)
    # One or two dated receipts have the same smallest equiprobable label set.
    first_counts=[sum(row[k,l] for l in range(3)) for row in rows.values() for k in range(3)]
    assert gcd(*first_counts)==gcd(*(n for row in rows.values() for n in row.values()))==4
    assert start//4==9523
    assert replaced==F(105,2)
    eps=F(data["independent_probability_error_example"])
    assert 2*eps<replaced/start
    columns,bell=verify_circuit()
    return {"denominator_all_six":start,"trained_and_direct_receipts":summary,
            "N_by_sign_k1_k2":{f:[[row[k,l] for l in range(3)] for k in range(3)]
                                 for f,row in rows.items()},
            "negative_double_one_frozen_n_resupplied_per_start":str(replaced/start),
            "possible_two_arm_probability_error_each":str(eps),
            "joint_partner_Bell_two_pair_raw_ideal":str(F(336,start)),
            "separable_two_pair_bound_at_same_flags":str(F(84,start)),
            "operator_columns_checked":columns,
            "conditional_Bell_plus_minus_for_single_receipt":bell}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    output=(json.dumps(solve(),ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
    target=HERE/"results.json"
    if check or target.exists():
        if target.read_bytes()!=output:
            raise SystemExit("2421 regenerated results disagree")
    else:
        with target.open("xb") as result:
            result.write(output)
    print("2421",hashlib.sha256(output).hexdigest()[:12])
