"""Exact 16-leaf oracle audit. No dense 65536-dimensional representation."""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path


def word_weights(n):
    h=n//2
    return [F(math.comb(n,h-j)-(math.comb(n,h-j-1) if j<h else 0),math.comb(n,h))
            for j in range(h+1)]


def project_good(vector):
    words=[w for w in range(16) if w.bit_count()==2]
    output={}
    for w,amplitude in vector.items():
        upper=w&~255
        for a in words:
            d=(a^(w&15)).bit_count()//2
            f=F((-1)**d,3*math.comb(2,d))
            for b in words:
                e=(b^((w>>4)&15)).bit_count()//2
                g=F((-1)**e,3*math.comb(2,e))
                v=upper+a+(b<<4)
                output[v]=output.get(v,0)+amplitude*f*g
    return {w:x for w,x in output.items() if x}


def oracle_step(vector, code):
    good=project_good(vector)
    states=set(vector)|set(good)
    return {v:(vector.get(v,0)-2*good.get(v,0))*(-1 if v in code else 1)
            for v in states}


def spin_distribution(vector):
    # Project on total J by integrating the true 16-spin rotation amplitude.
    # Variable z=(1+cos(theta))/2; use exact integrals of beta polynomials.
    norm=sum(x*x for x in vector.values())
    terms=[F(0)]*9
    for w,x in vector.items():
        for v,y in vector.items():
            d=(w^v).bit_count()//2
            terms[d]+=x*y*(-1)**d
    result=[]
    for j in range(9):
        value=F(0)
        for k in range(j+1):
            coeff=(-1)**(j-k)*math.comb(j,k)*math.comb(j+k,k)
            for d,a in enumerate(terms):
                beta=F(math.factorial(8-d+k)*math.factorial(d),math.factorial(9+k))
                value+=a*coeff*beta
        result.append((2*j+1)*value/norm)
    assert sum(result)==1 and min(result)>=0
    return result


def results():
    code0=int("0110100110010110",2)
    code1=65535^code0
    a,b=word_weights(16),word_weights(8)+[F(0)]*4
    rows=[]
    for sign in (-1,1):
        v={code0:F(1),code1:F(sign)}
        for n,c in enumerate((F(1),F(5,9),F(-11,81))):
            dist=spin_distribution(v)
            good=project_good(v)
            hit=sum(x*x for x in good.values())/2
            target=[(1+sign*(-1)**j)*(c*c*a[j]+(1-c*c)*b[j]) for j in range(9)]
            assert dist==target and sum(x*x for x in v.values())==2
            assert hit==[F(1,9),F(23,27)**2,F(241,243)**2][n]
            rows.append({"source_relative_sign":sign,"whole_iterations":n,"success":str(hit),
                         "p_J1":str(dist[1]),"p_J_above_4":str(sum(dist[5:])),
                         "full_J_distribution":[str(x) for x in dist]})
            if n<2:
                v=oracle_step(v,(code0,code1))
    # Independent, sacrificial singlet test of the full 2-word reflection.
    reflect=[F(0)]*9
    reflect[0]=(1-4*a[0])**2
    for j in range(2,9,2):
        reflect[j]=16*a[0]*a[j]
    assert sum(reflect)==1 and sum(p*j*(j+1) for j,p in enumerate(reflect))==F(64,9)
    px0=sum(p*F(math.comb(j,j//2),2**j)**2 for j,p in enumerate(reflect) if j%2==0)
    assert max(p/(2*j+1) for j,p in enumerate(reflect))==F(25,81)
    diff=F(4,15)*(1-F(121,6561))
    per_arm=400
    error_bound=math.exp(-per_arm*(float(diff)/2-.04)**2)
    return {"rows":rows,"odd_root_J1_unconditional_difference":str(diff),
            "unconditional_difference_decimal":round(float(diff),10),
            "misassignment_each_arm":.02,"iid_trials_each_arm":per_arm,
            "upper_bound_each_error_at_midpoint_threshold":round(error_bound,10),
            "global_singlet_challenge_J_weights":[str(p) for p in reflect],
            "global_singlet_oracle_P_Mz0_and_P_Mx0":["1",str(px0)],
            "global_singlet_oracle_mean_J2_hbar2":"64/9",
            "worst_case_trace_distance_lower_bound_from_even_J_and_Mz0":str(F(56,81)-F(1,5))}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    arg=parser.parse_args()
    data=(json.dumps(results(),indent=2)+"\n").encode()
    path=Path(__file__).with_name("independent_results.json")
    if arg.check:
        if path.read_bytes()!=data:
            raise SystemExit("independent results differ")
    else:
        path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
