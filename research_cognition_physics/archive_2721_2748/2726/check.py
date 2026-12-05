"""Round 2726. Native crossed rails, ordered cut budgets, and a uniform deadline certificate."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))


def edge_pulse(isometry, left, right, angle):
    before = isometry[[left, right]].copy()
    isometry[left] = math.cos(angle)*before[0] - 1j*math.sin(angle)*before[1]
    isometry[right] = math.cos(angle)*before[1] - 1j*math.sin(angle)*before[0]


def simulate(distance, schedule, angle):
    state = np.zeros((2*distance + 2, 2), dtype=complex)
    state[:2] = np.eye(2)
    ordered = np.zeros(distance + 1)
    ordered[0] = 1.
    for k in schedule:
        for left, right in [(2*k,2*k+3),(2*k+1,2*k+2)]:
            edge_pulse(state, left, right, angle)
            # A distinct interval contains only this edge. No two successive
            # ordered simplex indices can both advance within this interval.
            ordered[k + 1] += 2*abs(angle)*ordered[k]
    suffix_mass = np.abs(state[2*distance:,0])**2
    eta = float(np.sum(suffix_mass))
    out = state[2*distance:,:]
    if distance % 2:
        out = out[[1,0],:]
    assert np.allclose(out, np.eye(2)*out[0,0], atol=3e-14)
    # Orthogonal vacuum flags carry no reference information in either input.
    bell = np.array([1., 0., 0., 1.])/math.sqrt(2.)
    delta = np.outer(bell,bell) - np.eye(4)/4
    transform = np.kron(out, np.eye(2))
    trace_distance = np.linalg.svd(transform @ delta @ transform.conj().T,
                                   compute_uv=False).sum()/2.
    assert abs(trace_distance - .75*eta) < 1e-12
    assert eta <= min(1.,ordered[-1])+1e-11
    return {"arrival":round(eta,10), "ordered_J":round(ordered[-1],10),
            "bell_vs_independent_trace_distance":round(float(trace_distance),10)}


def certificate(budget, epsilon):
    need = 1-4*epsilon/3
    d = 0
    value = 1.
    while value >= need:
        d += 1
        value *= (2*budget)/d
    assert value < need <= value*d/(2*budget)
    return {"angular_budget":budget,"first_d_excluded_by_factorial":d,
            "factorial_bound":round(value,9),"required_relative_contrast":round(need,9)}


def run():
    examples = []
    for d in SPEC["directed_distances"]:
        for theta in SPEC["native_exchange_angles"]:
            forward = simulate(d, range(d), theta)
            backward = simulate(d, reversed(range(d)), theta)
            assert abs(forward["arrival"] - math.sin(theta)**(2*d)) < 1e-9
            if d > 1:
                assert backward["arrival"] == backward["ordered_J"] == 0.
            examples.append({"distance":d,"angle":round(theta,7),"outward":forward,"reverse":backward})
    return {"round":2726,"ordered_native_experiments":examples,
            "uniform_deadline_certificates":[certificate(s,SPEC["max_bell_failure"])
                                             for s in SPEC["deadline_angle_budgets"]]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        assert raw==path.read_bytes()
    else:
        path.write_bytes(raw)
    print("2726 verified",hashlib.sha256(raw).hexdigest()[:12])
