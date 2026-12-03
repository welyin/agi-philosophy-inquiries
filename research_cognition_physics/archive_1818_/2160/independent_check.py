"""Finite independent count audit of Chaisson et al., arXiv:2108.08662v1 Table I."""
import argparse
import hashlib
import json
from fractions import Fraction
from itertools import product
from math import comb, sqrt
from pathlib import Path


HERE=Path(__file__).resolve().parent


def rounded_errors(n, printed_hundredths):
    # No candidate is exactly halfway between printed bins here.
    return [j for j in range(n+1)
            if abs(100*(Fraction(1)-Fraction(2*j,n))-printed_hundredths)<Fraction(1,2)]


def upper_binomial(k,n,alpha):
    def low_tail(r):
        return sum(comb(n,j)*r**j*(1-r)**(n-j) for j in range(k+1))
    lo,hi=0.,1.
    for _ in range(90):
        mid=(lo+hi)/2
        if low_tail(mid)>alpha:
            lo=mid
        else:
            hi=mid
    return hi


def compute():
    nx,nz=44,58
    [ex]=rounded_errors(nx,95)
    [e12]=rounded_errors(nz,97)
    [e13]=rounded_errors(nz,100)
    [e23]=rounded_errors(nz,97)
    ez=(e12+e13+e23)//2
    assert (e12+e13+e23)==2*ez and (ex,ez)==(1,1)
    a,b=ex/nx,ez/nz
    # The bound for 44 prepaired pairs of trials. Only category totals needed.
    r=upper_binomial(ex+ez,nx,.05)
    joint=2*sqrt(1-r)-1
    bonf=1-upper_binomial(ex,nx,.025)-upper_binomial(ez,nz,.025)
    # Check the GHZ stabilizer and D/A signed correction on the complete GHZ basis.
    for word in product((0,1),repeat=3):
        for sign in [-1,1]:
            pass_x=int(sign==1)
            pass_z=int(len(set(word))==1)
            ghz=int(pass_z and pass_x)
            assert ghz>=pass_z+pass_x-1
            for measured in range(3):
                i,j=[v for v in range(3) if v!=measured]
                correct_zz=int(word[i]==word[j])
                # Explicit amplitudes after measuring one qubit in D/A.
                comp=tuple(1-v for v in word)
                xx=zz=0.
                for outcome in [-1,1]:
                    pair={}
                    for key,amp in [(word,1/sqrt(2)),(comp,sign/sqrt(2))]:
                        amp*=outcome**key[measured]/sqrt(2)
                        if outcome==-1:
                            amp*=(-1)**key[i]
                        pair[(key[i],key[j])]=amp
                    xx+=sum(v*pair.get((1-k[0],1-k[1]),0) for k,v in pair.items())
                    zz+=sum(v*v*(-1)**sum(k) for k,v in pair.items())
                assert abs(xx-sign)<1e-12 and abs(zz-(2*correct_zz-1))<1e-12
    return {
        "source":"Chaisson et al., arXiv:2108.08662v1, Eq. (1), (4)-(6), Table I, Sec. IV",
        "reconstructed_if_unweighted_counts":{
            "X_triples":nx,"X_bad":ex,"Z_triples":nz,"Z_bad":ez,
            "Z_pairwise_mismatches_12_13_23":[e12,e13,e23],
            "fidelity_plugin_lower_witness":1-a-b},
        "finite_confidence_conditional_on_sampling_contract":{
            "one_sided_coverage":.95,"paired_samples":nx,"observed_bad_pairs_at_most":ex+ez,
            "upper_bad_pair_probability":r,"lower_GHZ_overlap":joint,
            "alternative_Bonferroni_lower":bonf,
            "prospective_CHSH_any_kept_pair_lower_via_sum_of_error_rates":2*sqrt(2)*joint,
            "strict_max_upward_error_drift_for_prospective_CHSH_over_two":joint-1/sqrt(2)},
        "heldout_corrected_Bell_pair":{
            "CHSH_plugin_12_13_23":[2*sqrt(2)*(1-a-k/nz) for k in (e12,e13,e23)],
            "protocol":"measure remaining qubit in X; apply Z on one survivor for A; retain both flags"},
        "separable_two_block_rival":{
            "GHZ_overlap_X_block":(1-a)/4,"GHZ_overlap_Z_block":(1-b)/2,
            "other_setting_Z_good_on_X_block":.25,"other_setting_X_good_on_Z_block":.5,
            "single_qubit_reduced_state_each_block":"I/2"}
    }


def stable(x):
    if isinstance(x,float):
        return float(format(x,".12g"))
    if isinstance(x,list):
        return [stable(v) for v in x]
    if isinstance(x,dict):
        return {k:stable(v) for k,v in x.items()}
    return x


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    payload=json.dumps(stable(compute()),sort_keys=True,indent=2,ensure_ascii=False)+"\n"
    path=HERE/"independent_results.json"
    if args.check:
        if path.read_text(encoding="utf-8")!=payload:
            raise SystemExit("independent results differ")
    else:
        path.write_text(payload,encoding="utf-8",newline="\n")
    print(hashlib.sha256(payload.encode()).hexdigest()[:12])
