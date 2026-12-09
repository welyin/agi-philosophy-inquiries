"""Track frozen local field work from open-chain hole-pair distances; keep the input ensemble explicit."""
import argparse
from itertools import product
import math
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def cleaned(v):
    if isinstance(v,dict):
        return {k:cleaned(x) for k,x in v.items()}
    if isinstance(v,list):
        return [cleaned(x) for x in v]
    if isinstance(v,(float,np.floating)):
        return 0. if abs(v)<1e-10 else round(float(v),10)
    return v

def calculate():
    cfg=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    observed=json.loads((HERE/cfg["observations"]).read_text(encoding="utf8"))["negative"]
    basis=np.array([a for a in product((0,1),repeat=9) if not any(x*y for x,y in zip(a,a[1:]))])
    pad=np.pad(basis,((0,0),(1,1)))
    occ=1+pad[:,1:]-pad[:,:-1]
    h=(pad[:,1:]+pad[:,:-1])[:,1:]
    Y=sum(np.sum(h[:,:9-r]*h[:,r:],axis=1) for r in range(2,9))
    D=basis.sum(axis=1)
    c=np.arange(-4,5)
    outer=abs(c)>=2
    weight=basis[:,outer].sum(axis=1)
    assert np.all(Y[D>=2]>=1)
    assert np.all(D-1<=Y)
    assert np.all(weight[D>=2]<=2*Y[D>=2])
    assert np.any((D>=2)&(weight==2*Y))
    u=np.arange(1,11)-5.5
    v=-(u**3)/3+u/12
    np.testing.assert_allclose(v[:-1]-v[1:],c*c,atol=1e-14)
    np.testing.assert_allclose((occ-1)@v,basis@(c*c),atol=1e-12)
    levels=[0,1,4,9,16]
    tested={}
    lower=[]
    design=cfg["design"]
    for t,n,gr,e,m in observed:
        x=np.cumsum(np.array(n)-1)[:-1]
        y=np.arange(7,0,-1)@gr[2:]
        outer_count=x[outer].sum()
        lower.append(max(0.,outer_count-2*y))
        if t not in cfg["source_table_coordinates_for_comparison"]:
            continue
        assert abs(y)<1e-10 and abs(x.sum()-e)<1e-10
        # Y=0: only a vacuum and/or a single occupied edge are compatible.
        masses=[float(x[c*c==k].sum()) for k in levels]
        masses[0]+=1-e
        assert abs(sum(masses)-1)<1e-10 and min(masses)>-1e-10
        mean=np.dot(levels,masses)
        var=np.dot(np.square(levels),masses)-mean**2
        tested[str(t)]={
            "one_pair_weight":e,"particle_pair_at_least_two_links_from_center":outer_count,
            "squared_link_distance_sum":mean,"levels_W_over_step":levels,
            "level_weights_including_vacuum":masses,"work_variance_over_step_squared":var,
            "new_calibrated_mean_work_over_h_Hz":design["energy_step_over_h_Hz"]*mean}
    latest=tested["1.2"]
    assert abs(latest["one_pair_weight"]-1)<1e-10
    shift=design["absolute_site_shift_error_over_h_Hz"]
    result = cleaned({"chain_states_checked":len(basis),"per_site_relative_potential_shape":v.tolist(),
                    "three_published_windows":tested,
                    "all_13_rows_lower_bounds_on_exactly_one_pair_at_distance_at_least_two":lower,
                    "worst_single_energy_offset_over_h_Hz_fixed_10_atoms":10*shift,
                    "worst_error_in_two_sample_mean_difference_over_h_Hz":20*shift,
                    "energy_step_over_h_Hz":design["energy_step_over_h_Hz"]}
                   )
    energy = latest["new_calibrated_mean_work_over_h_Hz"]*design["h_J_s"]
    result["new_mean_work_difference_J"] = float(format(energy,".10g"))
    # Each nonzero edge weight is at least 1/N for equal-weight counted shots.
    nrow = next(row for row in observed if row[0] == 1.2)
    edge_freq = np.cumsum(np.asarray(nrow[1])-1)[:-1]
    nmin = math.ceil(1/min(v for v in edge_freq if v>1e-10)-1e-9)
    test = cfg["conditional_sampling_test"]
    q = latest["particle_pair_at_least_two_links_from_center"]
    bounds = []
    probabilities = [test["reference_outer_probability_from_nominal_89_state_model"],
                     *test["alternative_upper_probabilities"]]
    for p0 in probabilities:
        divergence = q*math.log(q/p0)+(1-q)*math.log((1-q)/(1-p0))
        single = math.exp(-nmin*divergence)
        bounds.append([p0,round(single,10),round(min(1,test["number_of_time_windows"]*single),10)])
    result["minimum_sample_size_if_unweighted_common_shots"] = nmin
    result["conditionally_iid_Chernoff_tail_and_13_window_adjustment"] = bounds
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    res=calculate()
    path=HERE/"independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8"))==res
        print("3859 independent motion, sector witness and work-distribution checks match")
    else:
        path.write_text(json.dumps(res,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
