"""Check intrinsic-length convergence, dyadic unwrapping and finite calibrated Bernoulli counts."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
TAU = 2 * math.pi


def reduce_angle(angle):
    return (angle + math.pi) % TAU - math.pi


def decode(observations):
    preceding = 0.0
    for principal in reversed(observations):
        preceding = principal + TAU * round((2*preceding-principal)/TAU)
    return preceding/2


def budgets(k, epsilon, delta):
    angles = [min(math.pi/8, 2*epsilon/math.sqrt(3))] + [math.pi/8]*k
    shots = [math.ceil(4*math.log(12*(k+1)/delta)/math.sin(angle)**2) for angle in angles]
    return angles, shots


def experiment(radius, rng):
    epsilon, delta = SPEC["epsilon"], SPEC["delta"]
    k = max(0, math.ceil(math.log2(8*radius/math.pi)))
    limits, shots = budgets(k, epsilon, delta)
    coordinates = [radius, -0.715*radius, radius/3]
    estimates = []
    for value in coordinates:
        principal = []
        for level, count in enumerate(shots):
            theta = 2*value/(2**level)
            expected = np.array([math.cos(theta), math.sin(theta)])
            p = np.clip((expected+1)/2, 0, 1)
            mean = 2*rng.binomial(count, p)/count-1
            principal.append(math.atan2(mean[1], mean[0]))
        estimates.append(decode(principal))
    measured_error = abs(math.dist(estimates,[0.,0.,0.])-math.dist(coordinates,[0.,0.,0.]))
    # This seed supplies one illustrative finite run; the coverage claim is analytic.
    assert measured_error <= epsilon
    stress_cases = 0
    for value in np.linspace(-radius, radius, 81):
        for initial_sign in (-1, 1):
            angles = [reduce_angle(2*value/(2**level)
                                   + initial_sign*(-1)**level*limit*.999)
                      for level, limit in enumerate(limits)]
            assert abs(decode(angles)-value) <= limits[0]/2+1e-11
            stress_cases += 1
    for sample_size, angle in zip(shots, limits):
        risk = 2*math.exp(-sample_size*math.sin(angle)**2/4)
        assert risk <= delta/(6*(k+1))
    r = math.dist(coordinates,[0.,0.,0.])
    lengths = [n*math.sin(min(r/n,math.pi/2)) for n in (1,16,256,4096,65536)]
    assert all(left <= right+1e-11 for left,right in zip(lengths,lengths[1:]))
    assert r-lengths[-1] <= r**3/(6*65536**2)+1e-11
    return {"R":radius,"depth":k,"all_trials":6*sum(shots),
            "bounded_angle_stress_cases":stress_cases,"example_distance_error":round(measured_error,8),
            "single_receipt":round(lengths[0],8),"finest_partition_sum":round(lengths[-1],8),
            "exact_length":round(r,8)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    options = parser.parse_args()
    rng = np.random.default_rng(SPEC["seed"])
    data = {"round":2723,"windows":[experiment(radius,rng) for radius in SPEC["radii"]]}
    target = HERE / "results.json"
    raw = (json.dumps(data,ensure_ascii=False,indent=2)+"\n").encode()
    if options.check:
        assert target.read_bytes()==raw
    else:
        target.write_bytes(raw)
    print("2723 verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
