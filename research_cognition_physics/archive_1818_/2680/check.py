"""Blind local retiming with a non-monotonic response and counted probe trials."""
import argparse
import hashlib
import json
from math import ceil, log
from pathlib import Path

import numpy as np

rng = np.random.default_rng(2680)
X = np.array([[0, 1], [1, 0]])
Z = np.diag([1, -1])
Y = np.array([[0, -1j], [1j, 0]])


def rx(a):
    return np.eye(2)*np.cos(a)-1j*X*np.sin(a)


def response(endpoint):
    u = np.clip(16*endpoint-1, 0., 1.)
    return u/2+.11*np.sin(2*np.pi*u)


def effective(endpoint):
    # Unknown common phase and a rotated, but input-independent, work bit.
    raw = np.exp(.43j*endpoint)*np.kron(rx(response(endpoint)/2), rx(3.7*endpoint))
    flip = np.kron(Z, np.eye(2))
    clean = flip @ raw.conj().T @ flip @ raw
    np.testing.assert_allclose(clean, np.kron(rx(response(endpoint)), np.eye(2)),
                               atol=1e-14)
    return clean[::2, ::2]


def measure(endpoint, n):
    state = effective(endpoint)[:, 0]
    p = (1-np.vdot(state, Y @ state).real)/2
    return 2*int(rng.binomial(n, p))/n-1


def calibrate(target, tol, risk):
    lo, hi = 1/16, 1/8
    step = trials = 0
    desired = np.sin(2*target)
    eta = tol/3
    while True:
        step += 1
        location = (lo+hi)/2
        alpha = risk/(step*(step+1))
        n = ceil(2*log(2/alpha)/eta**2)
        trials += n
        signal = measure(location, n)
        if abs(signal-desired) <= 2*eta:
            return location, step, trials
        if signal < desired:
            lo = location
        else:
            hi = location
        if step >= 60:
            raise RuntimeError("calibration exceeded numerical precision")


def run():
    e = 1.
    j = 0
    while np.allclose(effective(e), effective(e/2), atol=1e-14):
        e /= 2
        j += 1
    assert j == 3
    samples = response(np.linspace(e/2, e, 201))
    assert (np.diff(samples) < 0).any()
    assert np.all((samples >= 0) & (samples <= .51))
    records = []
    eps = .01
    bell = np.array([1, 0, 0, 1])/np.sqrt(2)
    for goal in [.105, .239, .422]:
        point, queries, n = calibrate(goal, eps, .01/3)
        output = np.kron(effective(point), np.eye(2)) @ bell
        exact = np.kron(rx(goal), np.eye(2)) @ bell
        difference = np.outer(output, output.conj())-np.outer(exact, exact.conj())
        distance = float(abs(np.linalg.eigvalsh(difference)).sum()/2)
        assert distance <= abs(response(point)-goal)+1e-12 <= eps+1e-12
        records.append(dict(goal=goal, location=point, queries=queries,
                            probe_trials=n, partner_distance=round(distance, 10)))
    return dict(round=2680, first_responsive_segment=j+1, error_limit=eps,
                family_failure_limit=.01, calibration=records,
                probe_trials=sum(r["probe_trials"] for r in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("results.json")
    result = run()
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(2680, hashlib.sha256(path.read_bytes()).hexdigest()[:12], result)
