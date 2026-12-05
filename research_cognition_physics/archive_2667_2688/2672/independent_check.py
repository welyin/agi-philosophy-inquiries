"""Three-site dark-port tests and certified finite-band alias gaps."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


THETA = math.acos((math.sqrt(5)-1)/2)
J = np.array([[0., -1.], [1., 0.]])


def same(a, b):
    assert np.linalg.norm(a-b) < 1e-11


def real_flow(vector, operator, time, first, second):
    # Scaling and squaring for the real exchange on the two selected words.
    width = vector.shape[1]
    matrix = np.zeros((3*width, 3*width))
    blocks = matrix.reshape(3, width, 3, width)
    blocks[first, :, second, :] = time*operator
    blocks[second, :, first, :] = time*operator
    count = math.ceil(math.log2(max(1., np.linalg.norm(matrix))))
    matrix /= 2**count
    term = np.eye(len(matrix))
    flow = term.copy()
    for order in range(1, 32):
        term = term @ matrix / order
        flow += term
    for _ in range(count):
        flow = flow @ flow
    return (flow @ vector.ravel()).reshape(vector.shape)


def witness(first, middle, seed):
    initial = np.zeros((3, len(seed)))
    initial[0] = seed
    one = real_flow(initial, first, math.pi/2, 0, 1)
    state = real_flow(initial, first, THETA, 0, 1)
    state = real_flow(state, middle, THETA, 1, 2)
    state = real_flow(state, first, THETA, 0, 1)
    same(np.linalg.norm(state), 1.)
    return float(np.linalg.norm(one[0])), float(np.linalg.norm(state[0]))


def product(u, v):
    # Ring of pairs (a,b) representing a+b*sqrt(5).
    a, b = u
    c, d = v
    return (a*c+5*b*d, a*d+b*c)


def certified_gap(max_k):
    # x_k=2*cos(k*THETA) via the integer Chebyshev recurrence.
    digits = 2*max_k+30
    unit = 10**digits
    root = math.isqrt(5*unit*unit)
    prev, x = (2, 0), (-1, 1)
    gaps = []
    for k in range(1, max_k+1):
        if k % 2:
            xx = product(x, x)
            xxx = product(x, xx)
            a, b = (xxx[j]+2*xx[j]-4*x[j] for j in range(2))
            if k == 1:
                assert a == b == 0
            else:
                first = a*unit+b*root
                second = first+b
                assert first*second > 0
                gaps.append((min(abs(first), abs(second)), max(abs(first), abs(second)), k))
        y = product((-1, 1), x)
        prev, x = x, (y[0]-prev[0], y[1]-prev[1])
    lo, hi, minimizer = min(gaps)
    assert all(hi < left for left, _, k in gaps if k != minimizer)
    cut = 8*(unit//10**12)
    return {"odd_cap": max_k, "worst_alias": minimizer,
            "lower_in_1e_minus12": lo//cut, "upper_in_1e_minus12": (hi+cut-1)//cut}


def explore():
    left = np.kron(np.eye(2), J)
    transverse = np.kron(J, np.diag([1., -1.]))
    # The middle switch has the same square but anticommutes with the first.
    same(left @ transverse, -transverse @ left)
    v = np.array([.5, -.5, .5, .5])
    rates = np.array([1., 3., 5., 11.])
    amplitudes = np.sqrt(np.array([.5, .1, .15, .25]))
    mixed = witness(np.kron(np.diag(rates), left), np.kron(np.diag(rates), transverse),
                    np.kron(amplitudes, v))
    c = np.cos(rates*THETA)
    same(mixed[0], 0.)
    same(mixed[1], np.linalg.norm(amplitudes*c*(c*c+c-1)))
    good = witness(left, transverse, v)
    same(np.array(good), np.zeros(2))
    value = math.cos(5*THETA)**2
    fake_rate = math.acos(value/(1-value))/THETA
    spoof = witness(5*left, fake_rate*left, v)
    same(np.array(spoof), np.zeros(2))
    gaps = [certified_gap(k) for k in [31, 101, 501]]
    # A near-alias input with two frequencies, both slightly mistuned.
    rates = np.array([1.000001, gaps[0]["worst_alias"] - 1e-6])
    tail = 0.01
    first = np.kron(np.diag(rates), J)
    a, b = witness(first, first, np.kron(np.sqrt([1-tail, tail]), [1., 0.]))
    delta = gaps[0]["lower_in_1e_minus12"]*1e-12
    upper = (a/.01)**2 + ((b+4*THETA*a)/delta)**2
    assert tail <= upper < .02
    return {"theta": round(THETA, 10), "mixed_alias_A_norms": [round(x, 10) for x in mixed],
            "unequal_middle_rates_passing_both": [5, round(fake_rate, 10)],
            "exact_gap_brackets": gaps, "tail_example_A_norms": [round(a, 11), round(b, 11)],
            "outside_one_percent_frequency_window_weight": tail,
            "estimated_upper": round(upper, 9)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(explore(), indent=2, allow_nan=False)+"\n").encode("utf-8")
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert data == path.read_bytes()
    else:
        path.write_bytes(data)
        print(data.decode("utf-8"))
    print("2672 independent PASS", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
