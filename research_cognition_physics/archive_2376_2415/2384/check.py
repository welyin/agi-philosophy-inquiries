"""Finite boundary work ranges and a timed displacement holdout for the old pulses."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def stroke(x, order):
    rate_time = order*max(0., x)
    return 1-math.exp(-rate_time)*sum(rate_time**j/math.factorial(j) for j in range(order))


def timed(centre, half_uncertainty, box_width, mean):
    t = centre/mean
    d = half_uncertainty/mean
    nodes, weights = np.polynomial.legendre.leggauss(48)
    def average(order):
        return sum(w*stroke(t + x*box_width/(2*mean),order)
                   for x,w in zip(nodes,weights))/2
    lo,hi = 0.,t
    for _ in range(70):
        mid = (lo+hi)/2
        if stroke(t-mid,1)>stroke(t+mid,3):
            lo = mid
        else:
            hi = mid
    gap = stroke(t-d,1)-stroke(t+d,3)
    return {"point_at_nominal":[stroke(t,1),stroke(t,3)],
            "largest_timing_half_uncertainty_fs_zero_amplitude_error":mean*lo,
            "worst_normalized_gap_with_registered_timing":gap,
            "sufficient_per_read_absolute_error_strict":gap/2,
            "centred_boxcar_average_known_kernel":[average(1),average(3)]}


def ranges(a,b,budget):
    work, used = a*b,(a*a+b*b)/2
    slack = budget-used
    assert slack > 0
    # A single finite sinusoid is entirely invisible to the bin averages.
    t = (np.arange(64)+.5)/64
    h = math.sqrt(2)*np.sin(2*math.pi*t)
    expected = np.array([work-slack,work+slack])
    for sign, target in zip((-1,1),expected):
        x,y = a+math.sqrt(slack)*h, b+sign*math.sqrt(slack)*h
        assert np.allclose([x.mean(),y.mean()],[a,b])
        assert np.isclose(np.mean(x*x+y*y)/2,budget)
        assert np.isclose(x@y/len(h),target)
        incoming,outgoing = (x+y)/2,(x-y)/2
        assert np.isclose(np.mean(incoming**2-outgoing**2),target)
    return {"work_from_bin_means":work, "budget_used_by_means":used,
            "sharp_net_work_interval":expected.tolist()}


def compute():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    old = json.loads((HERE/cfg["source"]).read_bytes())
    mean = old["proposed_holdout"]["assumed_common_source_mean_fs"]
    test = cfg["arrival_settings"]
    box = cfg["bounds_example"]
    outputs = {"finite_work_example":ranges(box["scaled_plateau_traction"],
            box["scaled_plateau_velocity"], box["total_characteristic_budget"]),
            "one_sided_source_displacement_test":timed(test["centre_fs"],
                test["half_uncertainty_fs"], test["boxcar_width_fs"],mean),
            "relative_energy_error_for_independent_separation_strict":1/17}
    return json.loads(json.dumps(outputs),parse_float=lambda x:round(float(x),10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(compute(),indent=2)+"\n").encode()
    path = HERE/"results.json"
    if args.check or path.exists():
        if path.read_bytes()!=raw:
            raise ValueError("Finite-work result differs")
    else:
        with path.open("xb") as handle:
            handle.write(raw)
    print("2384",hashlib.sha256(raw).hexdigest()[:12])
