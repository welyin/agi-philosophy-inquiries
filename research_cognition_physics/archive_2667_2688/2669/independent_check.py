"""Replay the feedback intervention and memory-dependent channel on the active sector."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def close(actual, wanted, tol=1e-10):
    assert np.linalg.norm(actual - wanted) < tol


def measure(number):
    return round(float(number), 9)


def mixer(first, second, angle):
    gate = np.eye(6)
    block = [first, second]
    c, s = math.cos(angle), math.sin(angle)
    gate[np.ix_(block, block)] = [[c, -s], [s, c]]
    return gate


def intervention():
    # Order: (0,S), (0,A), (0,B), (1,S), (1,A), (1,B);
    # the second symbol names the empty rail.
    x = math.acos(math.sqrt(2)*math.cos(3*math.pi/7))
    y = math.acos(math.sqrt(2)*math.cos(2*math.pi/7))
    route = mixer(3, 5, x+y) @ mixer(1, 0, x-y)
    beat = mixer(0, 3, math.pi/2) @ route
    start = np.eye(6)[:, 1]
    def probability(state):
        return np.linalg.norm(state[[2, 5]])**2
    enabled = probability(beat @ beat @ start)
    disabled = probability(beat @ route @ start)
    close(enabled, (math.sin(x-y)*math.sin(x+y))**2)
    close(disabled, 0.)
    embedding = np.eye(6)[:, [1, 0, 3, 5]]
    active = embedding.T @ beat @ embedding
    close(beat @ embedding, embedding @ active)
    close(np.linalg.matrix_power(active, 7), -np.eye(4))
    close(np.linalg.matrix_power(beat, 14), np.eye(6))
    return active, [measure(enabled), measure(disabled)]


def channel(beat, overlap):
    # The columns are indexed by the target's two controller sectors.
    p = np.diag([1., 1., 0., 0.])
    q = np.eye(4) - p
    k0 = (p + overlap*q) @ beat
    k1 = math.sqrt(1-overlap**2)*q @ beat
    close(k0.T @ k0 + k1.T @ k1, np.eye(4))
    return np.kron(k0, k0) + np.kron(k1, k1)


def new_flags(beat):
    unit = np.eye(4).ravel()/2
    mixed = np.outer(unit, unit)
    results = []
    for overlap in [0., .5, .9, 1.]:
        one = channel(beat, overlap)
        contraction = np.linalg.norm(np.linalg.matrix_power(one, 4)-mixed, ord=2)
        close(one @ unit, unit)
        close(unit @ one, unit)
        if overlap < 1:
            assert contraction < 1-1e-8
        numbers = []
        for steps in [14, 140, 14000]:
            evolved = np.linalg.matrix_power(one, steps)
            # Normalized overlap with the maximally entangled input.
            numbers.append(measure(np.trace(evolved) / 16))
        close(numbers[-1], 1/16 if overlap < 1 else 1, 1e-6)
        results.append(dict(flag_overlap=overlap, four_beat_contraction=measure(contraction),
                            entangled_return_at_14_140_14000=numbers))
    return results


def shared_flag(beat):
    p = np.diag([1., 1., 0., 0.])
    q = np.eye(4) - p
    z = p - q
    flip = np.array([[0., 1.], [1., 0.]])
    write = np.kron(p, np.eye(2)) + np.kron(q, flip)
    joint = write @ np.kron(beat, np.eye(2))
    results = []
    for steps in [1, 14, 140, 14000]:
        process = np.linalg.matrix_power(joint, steps)
        reduced = np.zeros((16, 16))
        for record in range(2):
            k = process[record::2, 0::2]
            reduced += np.kron(k, k)
        positive = np.linalg.matrix_power(beat, steps)
        negative = np.linalg.matrix_power(z @ beat, steps)
        mixture = (np.kron(positive, positive) + np.kron(negative, negative))/2
        close(reduced, mixture, 1e-9)
        if steps == 1:
            close(reduced, channel(beat, 0.))
        else:
            fidelity = np.trace(reduced)/16
            assert fidelity >= 0.5-1e-9
            results.append(measure(fidelity))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    beat, contrast = intervention()
    report = {"two_beat_B_vacancy_enabled_disabled": contrast,
              "fresh_flag_each_beat": new_flags(beat),
              "single_reused_flag_return_at_14_140_14000": shared_flag(beat)}
    data = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert path.read_bytes() == data
    else:
        path.write_bytes(data)
        print(data.decode("utf-8"))
    print("2669 independent PASS", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
