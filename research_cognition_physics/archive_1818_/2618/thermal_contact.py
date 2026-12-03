"""Compare the true thermal bath, a matched finite collision, and the time at which each mode reaches a reference."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from check import chain, occupation


def outputs(par):
    omega, sites=chain(par)
    config=par["natural_contact"]
    bond=sites[config["bond"][0]]-sites[config["bond"][1]]
    rates=config["damping_scale"]*bond**2
    t=config["time"]
    cold=occupation(omega,par["initial_temperature"])
    hot=occupation(omega,config["hot_reference_temperature"])
    def means(at_time):
        return hot + (cold-hot)*np.exp(-rates*at_time)
    current=means(t)
    taus=np.exp(-rates*t)
    # Stack both physical input and output modes in canonical quadrature units.
    c,s=np.diag(np.sqrt(taus)),np.diag(np.sqrt(1-taus))
    mixing=np.block([[c,s],[-s,c]])
    joint=mixing @ np.diag(np.r_[cold,hot]+.5) @ mixing.T
    assert np.allclose(np.diag(joint)[:len(omega)]-.5,current)
    assert np.max(abs(np.diag(joint)[:len(omega)]+np.diag(joint)[len(omega):]-(cold+hot+1)))<1e-12
    def distance_bound(at_time):
        n=means(at_time)
        rel=np.sum((1+n)*np.log((1+hot)/(1+n))+n*np.log(n/hot))
        return np.sqrt(max(0.,float(rel))/2)
    deadline=t
    while distance_bound(deadline)>.01:
        deadline+=t
    assert deadline==t or distance_bound(deadline-t)>.01
    from check import calculate
    target=calculate(par)["target_temperature_from_mean_budget"]
    ntarget=occupation(omega,target)
    hitting=-np.log((hot-ntarget)/(hot-cold))/rates
    assert np.ptp(hitting)>1
    dark_rig=(sites[0]-sites[-1])**2
    assert sum(dark_rig<1e-13)==1
    def val(x):
        return np.asarray(x).round(9).tolist()
    return {"contact_time":t,"calibrated_population_decay_rates":val(rates),
            "genuine_reservoir_heat_delivered_to_original_material":round(float(omega@(current-cold)),9),
            "temperatures_in_each_frequency_window":val(omega/np.log1p(1/current)),
            "times_to_reach_previously_budgeted_temperature_per_mode":val(hitting),
            "sampled_time_for_joint_trace_distance_at_most_0_01":deadline,
            "distance_bound_at_that_time":round(distance_bound(deadline),9),
            "uncoupled_mode_indices_for_outer_marker_difference":np.flatnonzero(dark_rig<1e-13).tolist()}


if __name__=="__main__":
    flag=argparse.ArgumentParser()
    flag.add_argument("--check",action="store_true")
    checking=flag.parse_args().check
    folder=Path(__file__).resolve().parent
    result=outputs(json.loads((folder/"inputs.json").read_text(encoding="utf-8")))
    path=folder/"thermal_contact_results.json"
    if checking:
        assert json.loads(path.read_text(encoding="utf-8"))==result
    else:
        path.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print("PASS",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
