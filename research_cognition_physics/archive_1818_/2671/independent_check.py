"""Replay two spatially disjoint switches in a common real word reservoir."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


J = np.array([[0., -1.], [1., 0.]])


def check(left, right):
    assert np.linalg.norm(left - right) < 1e-11


def number(x):
    return round(float(x), 10) if abs(x) > 1e-10 else 0.0


def act(amplitudes, which, generator, t):
    # Direct real exponential: independent of any complex tensor representation.
    check(generator, -generator.T)
    matrix = np.zeros((amplitudes.size, amplitudes.size))
    d = len(generator)
    blocks = matrix.reshape(4, d, 4, d)
    for word in range(4):
        blocks[word ^ which, :, word, :] = t*generator
    term = amplitudes.ravel()
    result = term.copy()
    for order in range(1, 65):
        term = (matrix @ term)/order
        result += term
    check(np.linalg.norm(term), 0.)
    check(np.linalg.norm(result), np.linalg.norm(amplitudes))
    return result.reshape(amplitudes.shape)


def initial(v):
    start = np.zeros((4, len(v)))
    start[0] = v
    return start


def local_test():
    left = np.kron(np.eye(2), J)
    transverse = np.kron(J, np.diag([1., -1.]))
    check(left @ transverse, -transverse @ left)
    v = np.array([.5, -.5, .5, .5])
    start = initial(v)
    results = []
    for theta in [0., math.pi/6, math.pi/2, math.pi]:
        right = math.cos(theta)*left+math.sin(theta)*transverse
        check(right @ right, -np.eye(4))
        first = act(start, 2, -left, math.pi/4)
        intervened = act(first, 1, -right, math.pi/2)
        after = act(intervened, 2, -left, -math.pi/4)
        control = act(first, 2, -left, -math.pi/4)
        control = act(control, 1, -right, math.pi/2)
        check(after[3], (right @ left-left @ right) @ v / 2)
        check(np.linalg.norm(control[2:]), 0.)
        check(np.linalg.norm(after[2:])**2, math.sin(theta)**2)
        results.append([number(theta/math.pi), number(np.linalg.norm(after[2:])**2),
                        number(np.linalg.norm(control[2:])**2)])
    return results


def double_test(frequencies, weights, t):
    w = np.asarray(frequencies)
    p = np.asarray(weights)
    check(p.sum(), 1.)
    generator = -np.kron(np.diag(w), J)
    v = np.zeros(2*len(w))
    v[::2] = np.sqrt(p)
    state = act(act(initial(v), 2, generator, t), 1, generator, t)
    reverse = act(act(initial(v), 1, generator, t), 2, generator, t)
    check(state, reverse)
    probabilities = np.sum(state**2, axis=1)
    first = probabilities[2]+probabilities[3]
    second = probabilities[1]+probabilities[3]
    joint = probabilities[3]
    prediction = np.sin(w*t)**2
    covariance = joint-first*second
    check(first, prediction @ p)
    check(second, first)
    check(covariance, ((prediction-first)**2) @ p)
    variance = ((w**2 - (w**2 @ p))**2) @ p
    upper = None
    if t*w.max() <= math.pi/4:
        upper = number(max(covariance, 0.) * (math.pi/(2*t*t))**2)
        assert upper >= variance-1e-8
        assert covariance <= t**4*variance+1e-12
    return dict(frequencies=frequencies, weights=weights, time=number(t),
                probabilities_00_01_10_11=[number(x) for x in probabilities],
                covariance=number(covariance), variance_squared_frequency=number(variance),
                short_time_variance_cap=upper)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = {
        "theta_over_pi_Aflip_interleaved_after": local_test(),
        "equal_switch_times_square_readout": [
            double_test([1., 2.], [.5, .5], math.pi/2),
            double_test([1., 2.], [.5, .5], math.pi/3),
            double_test([1., 2.], [.5, .5], math.pi/8),
            double_test([0., 1., 1., 2.5], [.1, .15, .5, .25], .3),
            double_test([2., 2.], [.25, .75], .3)
        ]
    }
    data = (json.dumps(results, indent=2, allow_nan=False) + "\n").encode("utf-8")
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert path.read_bytes() == data
    else:
        path.write_bytes(data)
    print("2671 independent PASS", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
