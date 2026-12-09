"""Finite reversible source preparation, thermodynamic ledger and an independent-bin test."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def binary_entropy(q):
    return -sum(v*math.log2(v) for v in (q,1-q) if v>0)

def prepare(q, error):
    table=np.zeros((2,2,2,2)) # thermal control, left, right, record
    def prob(b,p):
        return p if b else 1-p
    for state in np.ndindex(table.shape):
        b,l,r,flag=state
        weight=prob(b,q)*prob(l,q)*prob(r,q)*prob(flag,error)
        if state in [(1,1,0,0),(1,0,1,1)]:
            state=(1,r,l,1-flag)
        table[state]+=weight
    assert abs(table.sum()-1)<1e-12
    return table

def two_packet_kernel(a,steps):
    states=list(itertools.product(range(2),repeat=5))
    transition=np.eye(32)*(1-a)
    for i,s in enumerate(states):
        for j in range(1,5):
            y=list(s)
            y[0],y[j]=y[j],y[0]
            transition[i,states.index(tuple(y))]+=a/4
    kernel=np.linalg.matrix_power(transition,steps)
    targets=[]
    for w in [0,1]:
        i=states.index((w,0,0,1,1))
        j=states.index((w,1,1,0,0))
        targets.extend([kernel[i,j],kernel[j,i]])
    assert np.ptp(targets)<1e-12
    return float(targets[0])

def model_ranges(q,eq,ef):
    # Enclose monotone sorted ratio via t=q(1-2e);
    # independent-case bound uses interval arithmetic, no monotonicity assumption on odds ratio.
    lo,hi=q-eq,q+eq
    sorted_ratio=lambda t:((1+t)/(1-t))**2
    dlow=lo**2*(1-hi)*(1-2*ef)
    dhigh=hi**2*(1-lo)
    odds=lambda v:v/(1-v)
    fmin=odds(lo+dlow)/odds(hi-dlow)
    fmax=odds(hi+dhigh)/odds(lo-dhigh)
    return [[sorted_ratio(lo*(1-2*ef)),sorted_ratio(hi)],[fmin**2,fmax**2]]

def calculate():
    c=read(HERE/"inputs.json")
    base=read(HERE/c["base"])
    k=base["Boltzmann_J_per_K"]
    e=base["Planck_Js"]*read(HERE/c["gap"])["marker_gap_Hz"]
    t=read(HERE/c["mechanics"])["temperature_K"]
    q=1/(1+math.exp(e/(k*t)))
    old=read(HERE/c["earlier_supply"])
    a=old["per_slot_enable_probability"]
    kap=two_packet_kernel(a,old["steps_per_window"])
    table=prepare(q,0)
    pair=table.sum(axis=(0,3))
    left,right=pair[1,:].sum(),pair[:,1].sum()
    delta=q*q*(1-q)
    assert max(abs(left-q+delta),abs(right-q-delta))<1e-12
    for defect in [0,.005,.01,.02,.5]:
        pair_test=prepare(q,defect).sum(axis=(0,3))
        assert abs(pair_test[:,1].sum()-q-delta*(1-2*defect))<1e-12
    flag=table[:,:,:,1].sum()
    cond=0.
    for row in table.reshape(-1,2):
        if row.sum()>0: cond+=row.sum()*binary_entropy(row[1]/row.sum())
    assert abs(flag-delta)<1e-12 and abs(cond-2*delta)<1e-12
    per_model={}
    bands={str(y):model_ranges(q,c["q_half_error"],y) for _,y in c["p_flag_ranges"]}
    threshold=(bands["0.01"][0][0]+bands["0.01"][1][1])/2
    for name,x,y in [("same_prepared_pair",pair[0,1],pair[1,0]),
                      ("independent_matched_marginals",(1-left)*right,left*(1-right))]:
        plus,minus=kap*x**2,kap*y**2
        contrast=plus-threshold*minus
        per_model[name]={"positive":round(plus,10),"negative":round(minus,10),
            "ratio":round(plus/minus,8),"signed_contrast_clean_flags":round(contrast,10)}
    # Worst-case signed margin using a LOWER bound on the rare negative probability.
    lo,hi=q-c["q_half_error"],q+c["q_half_error"]
    vmin=lo*(1-hi)
    pminus_sorted=kap*(vmin*(1-hi))**2
    dmax=hi**2*(1-lo)
    pminus_indep=kap*((lo-dmax)*(1-hi-dmax))**2
    margin=min((bands["0.01"][0][0]-threshold)*pminus_sorted,
               (threshold-bands["0.01"][1][1])*pminus_indep)
    limit=margin/(1+threshold)
    maxbias=c["signed_bin_half_error"]
    # At the frozen bin error the ratio alone actually has overlapping ranges.
    def measured_ratio_range(v,err,paired):
        change=v*v*(1-v)*(1-2*err)
        left,right=v-change,v+change
        uv=v*(1-v)
        x,y=(uv+change,uv-change) if paired else ((1-left)*right,left*(1-right))
        pos,neg=kap*x*x,kap*y*y
        return [(pos-maxbias)/(neg+maxbias),(pos+maxbias)/(neg-maxbias)]
    obs=[measured_ratio_range(lo,.01,True),measured_ratio_range(hi,0,False)]
    assert max(row[0] for row in obs)<min(row[1] for row in obs)
    # Use the already calibrated return kernel instead. Test its permissible
    # relative error separately from the absolute single-bin readout error.
    kernel_rel=c["absolute_bin_follow_up"]["max_relative_return_kernel_error"]
    vmax=hi*(1-lo)
    sorted_max=kap*(vmax*(1-lo*(1-.02)))**2
    ind_min=pminus_indep
    biased_gap=(1-kernel_rel)*ind_min-(1+kernel_rel)*sorted_max-2*maxbias
    assert biased_gap>0
    # One-sided Bernstein for actually recorded Bernoulli samples, each arm
    # compared with the same midpoint threshold. Include readout in its mean.
    dmin=lo**2*(1-hi)*.98
    ind_max=kap*((hi-dmin)*(1-lo-dmin))**2
    upper=(1+kernel_rel)*max(ind_max,sorted_max)+maxbias
    radius=biased_gap/2
    n=math.ceil(2*(upper+radius/3)*math.log(1/.05)/radius**2)
    # Independently compute the conditional entropy before restoration with
    # a calibrated imperfect record, from the reversible preparation itself.
    fault = .01
    faulty_table = prepare(q,fault).reshape(-1,2)
    cond_fault = sum(row.sum()*binary_entropy(row[1]/row.sum()) for row in faulty_table if row.sum()>0)
    assert abs(cond_fault-(2*delta+(1-2*delta)*binary_entropy(fault)))<1e-12
    def temp(p):return e/(k*math.log((1-p)/p))
    return {"common_excited_probability":round(q,9),"left_right_output":list(map(lambda v:round(v,9),(left,right))),
            "population_equivalent_temperatures_K":[round(temp(left),7),round(temp(right),7)],
            "old_independent_two_bath_marginals":old["cold_and_hot_occupation"],
            "left_right_covariance":round(pair[1,1]-left*right,9),
            "bare_transfer_per_pair_J":float(delta*e),
            "flag_entropy_bits":round(binary_entropy(flag),9),"conditional_flag_entropy_bits":round(cond,9),
            "ideal_conditional_reset_cost_J":float(k*t*math.log(2)*cond),
            "one_percent_record_restore_bits":{"to_pure":round(cond_fault,8),
                "to_independent_original_purity":round(cond_fault-binary_entropy(fault),8)},
            "conditional_transition_probability_two_quanta":round(kap,9),"test":per_model,
            "two_quanta_ratio_enclosures":{key:[[round(x,7) for x in row] for row in val] for key,val in bands.items()},
            "signed_threshold":round(threshold,8),"admissible_absolute_bin_bias_lt":float(limit),
            "examples_ratio_only_after_frozen_readout_errors":[[round(x,7) for x in row] for row in obs],
            "max_negative_bin_sorted_before_error":round(sorted_max,10),
            "min_negative_bin_independent_before_error":round(ind_min,10),
            "remaining_negative_bin_gap_at_one_percent_return_kernel":round(biased_gap,10),
            "sufficient_independent_trials_per_candidate_absolute_bin":n,"scope":"conditional finite-source test; no claim of measured source or free reset"}

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=calculate()
    path=HERE/"results.json"
    if args.check:
        assert read(path)==result
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False))
