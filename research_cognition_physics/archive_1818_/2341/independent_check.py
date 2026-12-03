"""Selection losses and unconditioned, randomized source checks for the 15 x anti-3 experiment."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
WEIGHTS = (F(27,45), F(10,45), F(8,45))
ENERGIES = (F(6), F(9,2), F(9,4))


def maximum_affinity_squared(lower):
    """Complete unknown sector masses to maximize overlap with WEIGHTS."""
    if any(mass<0 for mass in lower) or sum(lower)>1+1e-12:
        raise ValueError("absolute accepted frequencies are inconsistent")
    probabilities=list(map(float,lower))
    weights=list(map(float,WEIGHTS))
    free=set(range(len(weights)))
    while free:
        remaining=1-sum(probabilities[i] for i in range(len(weights)) if i not in free)
        ratio=remaining/sum(weights[i] for i in free)
        clipped={i for i in free if probabilities[i]>ratio*weights[i]}
        if not clipped:
            for i in free:
                probabilities[i]=ratio*weights[i]
            break
        free-=clipped
    assert abs(sum(probabilities)-1)<1e-10
    value=sum(math.sqrt(w*p) for w,p in zip(weights,probabilities))**2
    return probabilities, min(1.,value)


def number(x):
    return float(f"{x:.12g}")


def calculate():
    ideal_mean=sum(p*e for p,e in zip(WEIGHTS,ENERGIES))
    retained=(F(1),F(54,55),F(0))
    rates=[p*k for p,k in zip(WEIGHTS,retained)]
    accepted=sum(rates)
    target=F(28,5)
    assert ideal_mean==5 and accepted==F(9,11)
    assert sum(a*e for a,e in zip(rates,ENERGIES))==target*accepted
    # Fractional knapsack: (target - middle energy)*accept <= (top-middle)*P(top).
    assert (target-ENERGIES[1])*accepted==(ENERGIES[0]-ENERGIES[1])*WEIGHTS[0]
    proportions=[r/accepted for r in rates]
    rows=[]
    for acceptance in (F(9,11),F(9,10),F(19,20),F(1)):
        absolute=[acceptance*r for r in proportions]
        completed,fidelity_cap=maximum_affinity_squared(absolute)
        rows.append({"total_accepted":str(acceptance),"raw_frequencies":[str(x) for x in absolute],
                     "most_favorable_full_distribution":list(map(number,completed)),
                     "upper_on_unconditional_source_fidelity":number(fidelity_cap)})
    # Synthetic example. Each calibration setting has its own 100k independent starts.
    trials=100_000
    alpha=.05
    energy_counts=[66_000,24_000,0]
    source_passes=99_900
    t=math.sqrt(math.log(4/alpha)/(2*trials))
    lower=[max(0,c/trials-t) for c in energy_counts]
    best_p,cap=maximum_affinity_squared(lower)
    threshold=source_passes/trials-t
    assert threshold>cap and rows[0]["upper_on_unconditional_source_fidelity"]==1.
    return {"round":2341,"source_distribution":[str(x) for x in WEIGHTS],
            "registered_sector_labels":["27","10","8"],"registered_sector_energies_in_Delta":[str(e) for e in ENERGIES],
            "all_start_mean":str(ideal_mean),"target_conditional_mean":str(target),
            "ideal_source_maximum_total_accepted":str(accepted),
            "selective_detector_acceptances":[str(x) for x in retained],
            "conditional_accepted_histogram":[str(x) for x in proportions],
            "loss_completion_for_that_histogram":rows,"synthetic_finite_count_example":{
                "starts_per_setting":trials,"source_successes":source_passes,"accepted_energy_counts":energy_counts,
                "missing_energy_counts":trials-sum(energy_counts),"joint_confidence_lower":1-alpha,
                "individual_probability_margin":number(t),"three_joint_lower_bounds":list(map(number,lower)),
                "best_hidden_completion_at_confidence_limits":list(map(number,best_p)),
                "source_fidelity_lower":number(threshold),"upper_from_accepted_counts":number(cap),
                "model_excluded_in_synthetic_example":True},"new_experimental_measurement":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    output=HERE/"independent_results.json"
    if args.check:
        if output.read_bytes()!=raw:
            raise SystemExit("2341 independent mismatch")
    else:
        with output.open("xb") as fp:
            fp.write(raw)
    print("2341 independent",sha256(raw).hexdigest()[:12])
