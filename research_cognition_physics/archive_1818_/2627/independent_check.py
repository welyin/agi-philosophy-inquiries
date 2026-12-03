"""Contract the two shared-vertex rings, including the untouched second ring."""
import argparse
import cmath
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def check_amplitudes(p, phi, crossed):
    # Tensor order H1,T1,H2,T2. All other vertices have unit contraction
    # except the two distinct input bases, each contributing sqrt(q) I.
    d=len(p)
    residue=[[0j]*d for i in range(d)]
    for i,j in itertools.product(range(d),repeat=2):
        h1,t1,h2,t2=(i,j,j,i) if crossed else (i,i,j,j)
        if h1==t1:
            value=math.sqrt(p[i]*p[j]*p[h1])
            residue[h2][t2]+=value
    first=sum(abs(v)**2 for row in residue for v in row)
    second_b=sum(abs(v)**2 for row in residue[3:] for v in row)/first
    amp=sum(math.sqrt(p[i])*residue[i][i]*(cmath.exp(1j*phi) if i>=3 else 1) for i in range(d))
    return first,second_b,abs(amp)**2


def run():
    p=[Fraction(4,14)]*3+[Fraction(1,14)]*2
    q=1/sum(1/v for v in p)
    assert q==Fraction(2,77) and all(q==v*(q/v) for v in p)
    s2=sum(v*v for v in p)
    s3=sum(v**3 for v in p)
    aa=sum(v*v for v in p[:3])
    bb=sum(v*v for v in p[3:])
    bright=sum(v**3 for v in p[3:])/s3
    fail=(sum(p[3:])-s3*bright)/(1-s3)
    phases=[0,math.pi/2,math.pi]
    direct=[check_amplitudes(list(map(float,p)),z,True) for z in phases]
    real=[(aa+bb)**2/s3,(aa**2+bb**2)/s3,(aa-bb)**2/s3]
    for (first,b,joint),target in zip(direct,real):
        assert math.isclose(first,float(s3))
        assert math.isclose(b,float(bright))
        assert math.isclose(joint,float(s3*target))
    straight=check_amplitudes(list(map(float,p)),0,False)
    assert all(math.isclose(x,y) for x,y in zip(straight,[1,1/7,1]))
    assert bright==Fraction(1,97) and fail==Fraction(13,85)
    assert real==[Fraction(625,679),Fraction(577,679),Fraction(529,679)]
    # Independent-edge control: its first tail contraction remains q for any
    # input. Each subsequent independent head/tail click has probability s3.
    lengths=[3,5]
    return {"q":str(q),"unmatched_marginals_s3":str(s3),"swapped_overlap":str(s2),
            "shared_site":{"first_bright":str(s3),"two_bright":str(s2*s2),
                   "just_one_each_orientation":str(s3-s2*s2),
                   "both_dark":str(1-2*s3+s2*s2),"spare_head_B_after_bright":str(bright),
                   "spare_head_B_after_dark":str(fail),"spare_head_B_unconditioned":"1/7",
                   "spare_head_excess_energy_given_bright_in_gap_units":str(bright-sum(p[3:])),
                   "conditional_second_bright_phi0_pi2_pi":list(map(str,real))},
            "pair_of_loaded_rings":{"first_full_read_swapped":str(q*s3),
                    "both_full_reads_swapped":str(q*q*s2*s2),
                    "both_full_reads_straight":str(q*q)},
            "raw_independent_blank_pair_through_two_loads_and_two_reads":{
                    "swapped":str(q**4*s2*s2),"decimal":float(q**4*s2*s2)},
            "ordinary_ring_vs_product_of_end_marginals":{
                str(L):{"ring":str(q),"product":str(q*s3**(L-1))} for L in lengths}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=json.dumps(run(),indent=2,sort_keys=True,ensure_ascii=False)+"\n"
    dest=HERE/"independent_results.json"
    if args.check:
        if dest.read_text(encoding="utf-8-sig")!=output:
            raise SystemExit("2627 independent result mismatch")
    else:
        dest.write_bytes(output.encode())
    print("2627 independent",hashlib.sha256(output.encode()).hexdigest()[:12])
