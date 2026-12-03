"""2673. Fixed four-site null tests for real, potentially asymmetric links."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

rng = np.random.default_rng(2673)
h = np.pi/2
theta = np.arccos(1/np.sqrt(3))


def frame():
    return np.linalg.qr(rng.normal(size=(4, 4)))[0]


Q = frame()
v = Q[:, 0]
core = np.zeros((4, 4))
core[:2, :2] = [[0, 1], [-1, 0]]
core[2:, 2:] = [[0, 7], [5, 0]]
scale = 1.6
first = scale*Q @ core @ Q.T
second = .71*frame() @ np.diag([1, 3, 5, 7]) @ frame().T
third = 1.13*frame() @ np.diag([1, 5, 3, 9]) @ frame().T


def initial(vector):
    state = np.zeros((4, 4))
    state[0] = vector
    return state


def step(state, edge, matrix, time):
    # Singular directions at the sending and receiving ends may differ.
    left, rates, right = np.linalg.svd(matrix)
    x = right @ state[edge]
    y = left.T @ state[edge+1]
    a, b = np.cos(time*rates), np.sin(time*rates)
    out = state.copy()
    out[edge] = right.T @ (a*x-b*y)
    out[edge+1] = left @ (b*x+a*y)
    return out


def lengths(inputs):
    return [round(float(np.linalg.norm(x)), 10) for x in inputs]


def test(vector, edge):
    start = initial(vector)
    full = step(start, 0, edge, h/scale)
    split = step(start, 0, edge, theta/scale)
    bridge = step(split, 1, second, h/.71)
    half = step(split, 1, second, h/(2*.71))
    parked = step(half, 2, third, h/1.13)
    side = step(parked, 1, second, h/(2*.71))
    final = step(side, 0, edge, theta/scale)
    np.testing.assert_allclose(side[1], split[1]/2, atol=1e-12)
    _, rates, right = np.linalg.svd(edge)
    predicted = right.T @ (((3*np.cos(theta*rates/scale)**2-1)/2)*(right @ vector))
    np.testing.assert_allclose(final[0], predicted, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(final), 1, atol=1e-12)
    return lengths((full[0], bridge[1], parked[2], final[0]))


def orientation_echo(edge):
    state = step(initial(v), 0, edge, h/(2*scale))
    return step(state, 0, -edge.T, h/(2*scale))[0]


def run():
    forward = test(v, first)
    reverse = test(v, -first.T)
    assert forward == reverse == [0.]*4
    mixture = test(np.sqrt(.6)*v + np.sqrt(.4)*Q[:, 2], first)
    assert mixture[:3] == [0.]*3 and mixture[3] > .1
    # An unoriented scalar rotation passes both frequency tests.
    scalar = np.eye(4)*scale
    assert test(v, scalar) == test(v, -scalar.T) == forward
    echoes = lengths([orientation_echo(first), orientation_echo(scalar)])
    assert echoes == [0., 1.]
    # Recover the whole accessible plane while retaining an asymmetric complement.
    u = first @ v/scale
    plane = np.column_stack([v, u])
    rot = np.array([[0, -1], [1, 0]])
    for k in [first, -first.T]:
        np.testing.assert_allclose(k @ plane, scale*plane @ rot, atol=1e-12)
    assert np.linalg.norm(first+first.T) > 10
    return dict(round=2673, single_forward=forward, single_reverse=reverse,
                mixed_5th_harmonic=mixture, orientation_echo_norms=echoes,
                readout="Euclidean residuals, not inferred probabilities")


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
    print(2673, hashlib.sha256(path.read_bytes()).hexdigest()[:12], result)
