"""Retain one real branch by parking rejected paths and undoing a test."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

d = 6
eye = np.eye(d)
start = np.eye(4*d)[:, :d]
rng = np.random.default_rng(2674)
h = np.pi/2
t = np.arccos(1/np.sqrt(3))


def skew(a, b):
    return np.kron(np.diag([1., a, b]), [[0, 1], [-1, 0]])


rotation = eye.copy()
rotation[2:, 2:] = np.linalg.qr(rng.normal(size=(4, 4)))[0]
A = skew(3, 2)
B = rotation @ skew(2, 1) @ rotation.T


def pulse(edge, k, angle):
    # Exponentiate the full real generator by independently diagonalising iG.
    g = np.zeros((4*d, 4*d))
    j = edge*d
    g[j+d:j+2*d, j:j+d] = k
    g -= g.T.copy()
    ev, u = np.linalg.eigh(1j*g)
    W = (u*np.exp(-1j*angle*ev)) @ u.conj().T
    assert np.max(abs(W.imag)) < 2e-13
    return W.real


def tests():
    bridge = pulse(1, eye, h/2)
    park = pulse(2, eye, h)
    for k in (A, B):
        split = pulse(0, k, t)
        yield pulse(0, k, h), 0
        yield bridge @ bridge @ split, 1
        yield park @ bridge @ split, 2
        yield split @ bridge @ park @ bridge @ split, 0
    yield pulse(0, B, h/2) @ pulse(0, A, h/2), 0


def extract(w, bad):
    forward = w @ start
    first = forward[d*bad:d*(bad+1)].copy()
    forward[d*bad:d*(bad+1)] = 0
    undo = w.T @ forward
    keep = undo[:d]
    rejects = np.vstack([first, undo[d:]])
    np.testing.assert_allclose(keep, eye-first.T @ first, atol=2e-12)
    np.testing.assert_allclose(keep.T @ keep+rejects.T @ rejects, eye, atol=2e-12)
    return keep, rejects, first


def known_rates():
    # Retain the source after removing 3x and 2x. Finally transfer twice
    # retaining the destination of each step, to remove the zero eigenvector.
    rates = np.array([0., 1., 2., 3.])
    v = np.ones(4)*.5
    for r in (3, 2):
        v *= np.cos(h*rates/r)
    v *= -np.sin(h*rates)**2
    np.testing.assert_allclose(v, [0, -np.sqrt(3/32), 0, 0], atol=1e-13)
    return round(float(v @ v), 10)


def run():
    steps = [extract(w, bad) for w, bad in tests()]
    dim = d-np.linalg.matrix_rank(np.vstack([s[2] for s in steps]), tol=1e-11)
    assert dim == 2
    cycle = eye.copy()
    for keep, _, _ in steps:
        cycle = keep @ cycle
    q = np.linalg.norm(cycle[2:, 2:], 2)
    assert 0 < q < 1
    assert np.linalg.norm(steps[0][0] @ steps[4][0]-steps[4][0] @ steps[0][0]) > .01
    x = np.sqrt([.2, .1, .25, .05, .3, .1])
    discarded = 0.
    rows = []
    for n in range(33):
        good = np.linalg.norm(x[:2])**2
        mass = float(x @ x)
        np.testing.assert_allclose([good, mass+discarded], [.3, 1], atol=2e-12)
        wrong = float(np.linalg.norm(x[2:]))
        assert wrong < np.sqrt(.7)*q**n+2e-12
        if n in [0, 1, 2, 4, 8, 16, 32]:
            rows.append([n, round(mass, 11), round(wrong/np.sqrt(mass), 11)])
        for keep, rejects, _ in steps:
            discarded += float(np.linalg.norm(rejects @ x)**2)
            x = keep @ x
    return dict(round=2674, dimension=int(dim), contraction=round(float(q), 10),
                rows_n_kept_squared_relative_residual=rows,
                finite_known_rates_kept_squared=known_rates())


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
    print(2674, hashlib.sha256(path.read_bytes()).hexdigest()[:12], result)
