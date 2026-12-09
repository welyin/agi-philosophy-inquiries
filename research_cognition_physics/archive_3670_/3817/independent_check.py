"""Store two sorted pairs before the source fires; reproduce their rare return bin."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def finite_kernel(gate, n):
    starts=tuple(itertools.product((0,1),repeat=5))
    m=np.eye(len(starts))*(1-gate)
    row={s:i for i,s in enumerate(starts)}
    for i,bits in enumerate(starts):
        for j in range(1,5):
            end=list(bits)
            end[0],end[j]=end[j],end[0]
            m[i,row[tuple(end)]]+=gate/4
    transition=np.linalg.matrix_power(m,n)
    coeff=[transition[row[w,1,1,0,0],row[w,0,0,1,1]] for w in (0,1)]
    assert abs(coeff[0]-coeff[1])<1e-14
    return float(coeff[0])


def initial_pair(q, defect):
    initial=np.zeros((2,2))
    for b,l,r,f in itertools.product((0,1),repeat=4):
        weight=q**(b+l+r)*(1-q)**(3-b-l-r)*(defect if f else 1-defect)
        if (b,l,r,f) in ((1,1,0,0),(1,0,1,1)):
            l,r=r,l
        initial[l,r]+=weight
    return initial


def calculate():
    cfg=read(HERE/"independent_inputs.json")
    prev_path=(HERE/cfg["source"]).resolve()
    prev=read(prev_path)
    early=read(prev_path.parent/prev["earlier_supply"])
    old=read(HERE/cfg["source_result"])
    mechanics=read(prev_path.parent/prev["mechanics"])
    constants=read(prev_path.parent/prev["base"])
    gap_hz=read(prev_path.parent/prev["gap"])["marker_gap_Hz"]
    q=1/(1+math.exp(constants["Planck_Js"]*gap_hz/(constants["Boltzmann_J_per_K"]*mechanics["temperature_K"])))
    kap=finite_kernel(early["per_slot_enable_probability"],early["steps_per_window"])
    assert abs(kap-old["conditional_transition_probability_two_quanta"])<5.1e-10
    v=q*(1-q)
    d=q*v
    common=np.array([1-q,q])
    for f,s in itertools.product((0.,.01,.5),cfg["point_retention"]):
        reset=s*np.eye(2)+(1-s)*np.repeat(common[:,None],2,axis=1)
        delivered=reset@initial_pair(q,f)@reset.T
        left,right=delivered[1].sum(),delivered[:,1].sum()
        diff=s*d*(1-2*f)
        np.testing.assert_allclose([left,right,delivered[1,0],left*(1-right),delivered[1,1]],
                                   [q-diff,q+diff,v-diff,v-diff+diff**2,q*q],atol=1e-14)
    lo=q-prev["q_half_error"]
    hi=q+prev["q_half_error"]
    defect=prev["p_flag_ranges"][0][1]
    dmin=lo**2*(1-hi)*(1-2*defect)
    dmax=hi**2*(1-lo)
    vmax=hi*(1-lo)
    rel=prev["absolute_bin_follow_up"]["max_relative_return_kernel_error"]
    per_bin=prev["signed_bin_half_error"]

    def limits(smin,smax):
        paired_hi=(1+rel)*kap*(vmax-smin*dmin)**2+per_bin
        independent_lo=(1-rel)*kap*((lo-smax*dmax)*(1-hi-smax*dmax))**2-per_bin
        return paired_hi,independent_lo,independent_lo-paired_hi

    def record(smin,smax):
        return [round(v,12) for v in limits(smin,smax)]

    thresholds={str(s):record(s,1) for s in cfg["minimum_only_examples"]}
    points={str(s):record(s,s) for s in cfg["point_retention"]}
    # In the unstratified case gap(s,1) increases strictly across [0,1].
    assert limits(0,1)[2]<0<limits(1,1)[2]
    lower,upper=0.,1.
    for _ in range(60):
        mid=(lower+upper)/2
        if limits(mid,1)[2]>0:
            upper=mid
        else:
            lower=mid
    sstar=(lower+upper)/2
    wait=cfg["demo_wait_s"]
    block_unheralded=read(HERE/cfg["source_herald"])["one_way_probability_with_registered_errors"][0]
    remaining=limits(.99,1)[2]
    return {"retention_rate_of_original_work_bit_if_copied_s_inv":mechanics["recovery_rate_s"],
            "retention_at_200ns_if_work_bit_rate_copied":math.exp(-mechanics["recovery_rate_s"]*wait),
            "calibrated_return_kernel":round(kap,12),
            "minimum_only_retention_sorted_upper_competitor_lower_and_gap":thresholds,
            "calibrated_retention_sorted_upper_competitor_lower_and_gap":points,
            "sufficient_unstratified_min_retention_strictly_above":round(sstar,12),
            "required_storage_lifetime_for_200ns_s":float(f"{-wait/math.log(sstar):.12g}"),
            "maximum_wait_if_unisolated_s":float(f"{-math.log(sstar)/mechanics['recovery_rate_s']:.12g}"),
            "max_unspecified_conditional_joint_TV_per_candidate_if_s_ge_099":round(remaining/2,12),
            "sufficient_whole_run_joint_trace_distance_if_only_preherald_bound":float(f"{block_unheralded*remaining/4:.12g}"),
            "negative_bin_clean_q_at_half_retention":[round(kap*(v-.5*d)**2,12),round(kap*(v-.5*d+(.5*d)**2)**2,12)]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    path=HERE/"independent_results.json"
    if args.check:
        assert result==read(path)
    else:
        with path.open("x",encoding="utf8",newline="\n") as output:
            output.write(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(result,ensure_ascii=False))
