"""Efimov exponents from an STM Mellin integral; compare independent published thermal samples."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
# Huang et al. PRA 90, 043636 (2014), Table I, §§ II, V, VII.
# Huang et al. PRL 112, 190401 (2014), quoted primary Cs uncertainties including field mapping.
CS_EXC=20190.
CS_SIGMA=1200.
CS_RVDW=101.1
LI_RVDW=31.26
LI_A=(.00678,.00006)
LI_B=(.00674,.00013)
PAIR_ABS=[(8671,38),(2866,3),(5728,16)]  # 12,13,23 at fitted T=0 crossing 891 G, in a0
UNIVERSAL_CONVERSION=1.508


def bisect(fun):
    lo,hi=.01,2.
    assert fun(lo)>0 and fun(hi)<0
    for _ in range(55):
        mid=(lo+hi)/2
        if fun(mid)>0:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def stm_root(count,nd=160):
    x,weights=np.polynomial.legendre.leggauss(nd)
    # T(s) at x=q/p=e^y; even log kernel. One spectator couples to count-1 others.
    limit=32.
    y=limit*(1+x)/2
    kernel=2*np.arctanh(.5/np.cosh(y))
    coeff=4*(count-1)/(math.sqrt(3)*math.pi)
    root=bisect(lambda s: coeff*limit/2*float(np.dot(weights,kernel*np.cos(s*y)))-1)
    angular_root=bisect(lambda s:
        (4*(count-1)/math.sqrt(3))*math.sinh(math.pi*s/6)/(s*math.cosh(math.pi*s/2))-1)
    tail_bound=coeff*(8/3)*math.exp(-limit)
    assert abs(root-angular_root)<2e-12
    return root,tail_bound


def solve():
    exponents={}
    for count in [3,2]:
        s,tail=stm_root(count)
        s_lo,_=stm_root(count,96)
        assert abs(s-s_lo)<5e-12
        scale=math.exp(math.pi/s)
        exponents[str(count)]=dict(s=s,length_ratio=scale,squared_length_ratio=scale**2,
                                   truncation_bound_on_kernel=tail)
    ell=exponents["3"]["length_ratio"]
    li_k,li_s=LI_A
    const=UNIVERSAL_CONVERSION*ell*CS_RVDW/LI_RVDW
    cs_pred=const/CS_EXC
    boxes={}
    for k in [1,2,3]:
        lo_cs,hi_cs=const/(CS_EXC+k*CS_SIGMA),const/(CS_EXC-k*CS_SIGMA)
        lo_li,hi_li=li_k-k*li_s,li_k+k*li_s
        boxes[str(k)]=dict(cs_to_li_kappa=[lo_cs,hi_cs],li_measurement=[lo_li,hi_li],
                           gap=lo_li-hi_cs,
                           length_ratio_li_over_cs=[lo_cs/hi_li,hi_cs/lo_li])
    unfitted=LI_B[0]-li_k
    minimum_pair=min(a for a,_ in PAIR_ABS)
    s=exponents["3"]["s"]
    # Compare two real three-body log-boundaries at R=3, R*=1 or 2 (same angular input).
    radial=[.5+s/math.tan(s*math.log(3/r_star)) for r_star in [1.,2.]]
    return dict(exponents=exponents, independent_real_boundaries_at_same_R=radial,
                calibrated_Li_A_kappa_and_sigma=list(LI_A),heldout_Li_B_kappa_and_sigma=list(LI_B),
                hotter_minus_colder_kappa=unfitted,
                warmer_minus_colder_z_if_independent=unfitted/math.hypot(li_s,LI_B[1]),
                warm_cold_difference_box=[unfitted-li_s-LI_B[1],unfitted+li_s+LI_B[1]],
                excited_Cs_predicts_Li_kappa_if_equal_reduced_scale=cs_pred,
                ratio_reduced_a_minus_Li_over_Cs=cs_pred/li_k,
                paired_input_boxes=boxes,
                pair_lengths_at_891_gauss_a0=[[-a,da] for a,da in PAIR_ABS],
                longest_to_shortest_pair_ratio=PAIR_ABS[0][0]/minimum_pair,
                shortest_pair_over_vdw=minimum_pair/LI_RVDW,
                possible_log_window_in_ideal_periods=math.log(minimum_pair/LI_RVDW)/math.log(ell))


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=5e-13)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    flags=parser.add_mutually_exclusive_group()
    flags.add_argument("--check",action="store_true")
    flags.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result=solve()
    dest=HERE/"independent_results.json"
    if args.write:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    elif not same(result,json.loads(dest.read_text(encoding="utf8"))):
        raise SystemExit("Independent persistent results differ")
    else:
        print("2991 two STM kernels, independent Li thermal set and Cs-to-Li transfer checked.")
