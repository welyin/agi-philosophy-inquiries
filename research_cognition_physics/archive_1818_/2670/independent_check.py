"""Held-out readout and angular quantization tests for round 2670."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def read(state, fraction):
    weight = np.abs(state)**2
    weight /= weight.sum()
    return (1-fraction)*weight + fraction*weight**2 / (weight @ weight)


def rounded(x):
    return 0. if abs(x) < 1.e-14 else float(f"{x:.10g}")


def test_record(d, fraction):
    # Fix component 0. A legal transition splits a competing word into two.
    t = 1/(1+2**0.25)
    start = np.zeros(d, complex)
    start[:2] = np.sqrt([t, 1-t])
    end = start.copy()
    end[1:3] = start[1] * np.array([1., -1j])/math.sqrt(2)
    drift = read(end, fraction)[0] - read(start, fraction)[0]
    exact = fraction * (3-2*math.sqrt(2))
    assert abs(drift-exact) < 1.e-14
    rng = np.random.default_rng(d)
    observed = 0.
    deviation = 0.
    for _ in range(160):
        state = rng.normal(size=d) + 1j*rng.normal(size=d)
        state /= np.linalg.norm(state)
        spinor = rng.normal(size=2) + 1j*rng.normal(size=2)
        a,b = spinor/np.linalg.norm(spinor)
        after = state.copy()
        after[1:3] = [[a,b],[-b.conjugate(),a.conjugate()]] @ state[1:3]
        before_p = read(state, fraction)
        observed = max(observed, abs(read(after, fraction)[0]-before_p[0]))
        deviation = max(deviation, np.max(np.abs(before_p-np.abs(state)**2)))
    assert observed <= exact + 1.e-13
    assert deviation <= (d+4)*exact + 1.e-13
    return dict(d=d, mixture=fraction, saturating_weight=rounded(t),
                maximal_spectator_error=rounded(drift),
                sample_spectator_error=rounded(observed),
                sample_probability_error=rounded(deviation),
                bound_each_word=rounded(min(1.,(d+4)*exact)))


def test_partner(pulses):
    # Deliver the last of three cells to the service port, then return it.
    # Its old Bell partner is outside the lab. Route at logical SWAP level.
    angle = (23+0.49)*2*math.pi/4096
    nearest = 23*2*math.pi/4096
    state = np.zeros((2,2,2,2),complex)
    state[0,1,0,0] = state[0,1,1,1] = 1/math.sqrt(2)

    def apply(a):
        arranged = state.swapaxes(1,2).swapaxes(0,1)
        for _ in range(pulses):
            arranged = math.cos(a)*arranged-1j*math.sin(a)*arranged[::-1]
        return arranged.swapaxes(0,1).swapaxes(1,2)

    desired, actual = apply(angle), apply(nearest)
    marginal_error = 0.
    for axis in (2,3):
        ref = np.moveaxis(desired,axis,0).reshape(2,-1)
        out = np.moveaxis(actual,axis,0).reshape(2,-1)
        marginal_error = max(marginal_error,np.linalg.norm(ref@ref.conj().T-out@out.conj().T))
    assert marginal_error < 1.e-12
    joint = np.linalg.norm(actual-np.vdot(desired,actual)*desired)
    assert abs(joint-abs(math.sin(pulses*(angle-nearest)))) < 1.e-12
    gate_bound = pulses*2*abs(math.sin((angle-nearest)/2))
    assert joint <= gate_bound+1.e-13
    # Verify the joint error using a two-outcome Helstrom test.
    delta = np.outer(actual,actual.conj())-np.outer(desired,desired.conj())
    assert abs(np.linalg.eigvalsh(delta)[-1]-joint) < 1.e-12
    return dict(pulses=pulses, service_period_steps=4096,
                exact_one_side_error=0., joint_distance=rounded(joint),
                sum_of_operator_errors=rounded(gate_bound))


def run():
    return {"round":2670,
            "record_challenge":[test_record(d,p) for d in (3,4,8)
                                for p in (0.,0.002,1.)],
            "partner_challenge":[test_partner(r) for r in (1,37,300)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    result = run()
    payload = json.dumps(result,indent=2)+"\n"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise SystemExit("Mismatch in round 2670 independent replay")
    else:
        path.write_text(payload,encoding="utf-8")
    print("2670 independent PASS",hashlib.sha256(payload.encode()).hexdigest()[:12])
