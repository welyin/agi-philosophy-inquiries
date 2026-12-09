"""Infer both ordered heat-ticket distributions from one binary equilibrium calibration."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STATES = list(itertools.product(range(2), range(3), range(2)))
TRITS = np.arange(-1, 2)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def gate(port, transmission):
    matrix = np.eye(len(STATES))
    for addr, (i, r, j) in enumerate(STATES):
        if port == "low" and (i, r) == (1, 0):
            peer = (0, 1, j)
        elif port == "high" and (r, j) == (1, 1):
            peer = (i, 2, 0)
        else:
            continue
        other = STATES.index(peer)
        stay, hop = math.sqrt(1-transmission), math.sqrt(transmission)
        matrix[np.ix_([addr, other], [addr, other])] = [[stay, -hop], [hop, stay]]
    return matrix


def preparation(p, thermal, high, eta):
    values = []
    for i, r, j in STATES:
        conditional = thermal[r]*(high if j else 1-high)
        if i == 0 and r < 2:
            conditional += eta * (-1)**(r+j)
        values.append((p if i else 1-p) * conditional)
    values = np.array(values)
    assert min(values) > 0
    np.testing.assert_allclose(values.sum(), 1)
    return values


def tickets(transition, weights):
    bins = np.zeros((2, 3, 3))
    for z, (i, _, j) in enumerate(STATES):
        for target, (ii, _, jj) in enumerate(STATES):
            bins[i, ii-i+1, jj-j+1] += weights[z]*transition[target, z]
    return bins


def forecast(calibration, p0, p):
    """Rows ±1 reveal the first preparation; center-row weights need exit isolation."""
    t0, t1 = (1-p)/(1-p0), p/p0
    plus_in_zero = p0 * calibration.sum(axis=0) - calibration[2]
    central = t0*calibration[1] + (t1-t0)*plus_in_zero
    forward = np.stack((t1*calibration[0], central, t0*calibration[2]))
    reverse_opposite = np.stack((t0*calibration[0], central, t1*calibration[2]))
    return forward, reverse_opposite[::-1, ::-1]


def entropy_means(forward, reverse, alpha):
    return [float(alpha * TRITS @ tbl.sum(axis=1)) for tbl in (forward, reverse)]


def simulate(p0, p, thermal, high, gaps_in_ticks, transmissions, eta):
    low = gate("low", transmissions[0])
    upper = gate("high", transmissions[1])
    operator = upper @ low
    np.testing.assert_allclose(operator.T @ operator, np.eye(len(STATES)), atol=1e-14)
    ticks = np.array([gaps_in_ticks[0]*i+[0,gaps_in_ticks[0],sum(gaps_in_ticks)][r]+gaps_in_ticks[1]*j
                      for i,r,j in STATES])
    np.testing.assert_allclose(ticks[:,None]*operator, operator*ticks)
    forward, reverse = operator**2, operator.T**2
    baseline = preparation(p0,thermal,high,0)
    match = tickets(forward,baseline).sum(axis=0)
    pred_f,pred_r = forecast(match,p0,p)
    direct = preparation(p,thermal,high,0)
    measured_f = tickets(forward,direct).sum(axis=0)
    measured_r = tickets(reverse,direct).sum(axis=0)
    np.testing.assert_allclose(pred_f, measured_f, atol=1e-14)
    np.testing.assert_allclose(pred_r, measured_r, atol=1e-14)
    alpha = math.log((1-p)/p)-math.log((1-p0)/p0)
    mirror = measured_r[::-1,::-1]
    np.testing.assert_allclose(measured_f,np.exp(alpha*TRITS[:,None])*mirror,atol=1e-14)
    sigma = entropy_means(measured_f,measured_r,alpha)
    for tbl,other,mean in [(measured_f,measured_r,sigma[0]),(measured_r,measured_f,sigma[1])]:
        live = tbl>1e-14
        divergence = np.sum(tbl[live]*np.log(tbl[live]/other[::-1,::-1][live]))
        np.testing.assert_allclose(divergence,mean)
        np.testing.assert_allclose(np.sum(tbl*np.exp(-alpha*TRITS[:,None])),1)
    result={"forward":pred_f.tolist(),"reverse":pred_r.tolist(),"alpha":alpha,
            "mean_entropy_production_forward_reverse":sigma,
            "mean_high_trit_forward_reverse":[float(tbl.sum(axis=0)@TRITS) for tbl in (pred_f,pred_r)]}
    if eta:
        correlated = preparation(p,thermal,high,eta)
        np.testing.assert_allclose(correlated.reshape(2,3,2).sum(axis=2),direct.reshape(2,3,2).sum(axis=2))
        np.testing.assert_allclose(correlated.reshape(2,3,2).sum(axis=1),direct.reshape(2,3,2).sum(axis=1))
        for first in [0.1,p0,p,0.75]:
            base=preparation(first,thermal,high,0)
            changed=preparation(first,thermal,high,eta)
            np.testing.assert_allclose(tickets(forward,base),tickets(forward,changed),atol=1e-14)
        changed_reverse=tickets(reverse,correlated).sum(axis=0)
        difference=changed_reverse-measured_r
        np.testing.assert_allclose(difference[1,0],(1-p)*eta)
        np.testing.assert_allclose(difference[2,1],-(1-p)*eta)
        ratios = correlated/direct
        target_given_start = np.broadcast_to(alpha,forward.shape)*np.array([s[0] for s in STATES])[:,None]
        target_given_start -= alpha*np.array([s[0] for s in STATES])[None,:]
        log_odds = target_given_start + np.log(ratios[None,:]/ratios[:,None])
        paths=forward*correlated[None,:]
        opposite=reverse.T*correlated[:,None]
        np.testing.assert_allclose(paths, np.exp(log_odds)*opposite,atol=1e-14)
        result["correlated_counterexample"]={
            "conditional_eta":eta,"reverse":changed_reverse.tolist(),
            "reverse_high_absorption_mean_trit":float(changed_reverse.sum(axis=0)@TRITS),
            "max_forward_cell_change":float(np.max(abs(tickets(forward,correlated)-tickets(forward,direct)))),
            "reverse_cell_gap":float(difference[1,0]),
            "mean_complete_active_path_log_odds_forward":float(np.sum(paths*log_odds))}
    return result,match


def calculate():
    cfg=read(HERE/"inputs.json")
    old_cfg=HERE/cfg["calibration"]
    cal=read(old_cfg)
    source=read(old_cfg.parent/cal["thermal_setup"])
    old=read(HERE/cfg["old_reweighting"])
    reference=read(old_cfg.parent/cal["thermal_results"])
    p0=source["preparations"]["matched"]
    p=source["preparations"][cfg["trial"]]
    beta=-math.log(source["low_reference_ratio"])/source["low_gap"]
    a,b=source["low_gap"],old["high_gap"]
    ticks=tuple(round(gap/source["money_unit"]) for gap in (a,b))
    assert ticks==(5,8) and 2*sum(ticks)==source["reserve_ticks"]
    high=1/(1+math.exp(beta*b))
    thermal=np.exp(-beta*np.array([0,a,a+b]))
    thermal/=thermal.sum()
    full,match=simulate(p0,p,thermal,high,ticks,[1.,1.],cfg["conditional_correlation"])
    partial,_=simulate(p0,p,thermal,high,ticks,cal["validation_transmission_probabilities"],0.)
    frozen=np.array(reference["cases"]["matched"]["joint_low_by_high"])
    np.testing.assert_allclose(match,frozen,atol=7e-11,rtol=0)
    real_f,real_r=forecast(frozen,p0,p)
    np.testing.assert_allclose(real_f,full["forward"],atol=1e-10)
    np.testing.assert_allclose(real_r,full["reverse"],atol=1e-10)
    for name,prepared in source["preparations"].items():
        fitted,_=forecast(frozen,p0,prepared)
        np.testing.assert_allclose(fitted,reference["cases"][name]["joint_low_by_high"],atol=1e-10)
    t0,t1=(1-p)/(1-p0),p/p0
    slope=t1-t0
    amp=max(t0,t1,abs(slope*p0)+abs(t0+slope*p0)+abs(slope*(p0-1)))
    calibration_cell=cal["calibration_one_cell_sampling_halfwidth"]+cal["calibration_total_variation"]
    prediction=amp*calibration_cell+cal["holdout_preparation_probability_tolerance"]
    sampling=cfg["holdout_cell_sampling_halfwidth"]
    trials=math.ceil(math.log(36/cfg["combined_holdout_failure"])/(2*sampling**2))
    gap=full["correlated_counterexample"]["reverse_cell_gap"]
    combined=prediction+sampling+cfg["holdout_total_variation"]
    assert gap > 2*combined
    return {"full_swaps":full,"partial_swaps":partial,
            "prediction_from_saved_equilibrium_forward":real_f.tolist(),
            "prediction_from_saved_equilibrium_reverse":real_r.tolist(),
            "calibration_linear_linf_amplification":amp,"prediction_cell_bound":prediction,
            "two_holdouts_trials_per_order":trials,"prediction_plus_observation_cell_bound":combined,
            "calibration_trials":old["calibration_trials"]}


def equivalent(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equivalent(v,b[k]) for k,v in a.items())
    return np.allclose(a,b,rtol=1e-10,atol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        assert equivalent(result,read(HERE/"results.json"))
        print("2912 reconstructed joint tables, both gate orders and correlated preparation checked")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
