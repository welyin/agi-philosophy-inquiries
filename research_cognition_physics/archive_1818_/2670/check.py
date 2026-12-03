"""2670. Pulse simulation in the complete four-excitation sector."""
import argparse
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

h = np.pi/4
words = [sum(1 << a for a in c) for c in itertools.combinations(range(12), 4)]
index = {w: j for j, w in enumerate(words)}
logical = [index[sum(1 << (3*j+k) for j, k in enumerate(bits))]
           for bits in itertools.product((0, 1), repeat=4)]


@lru_cache(None)
def pairs(a, b):
    i, j = sorted((a, b))
    assert i//3 == j//3 or (
        j//3 == i//3 + 1 and (i%3, j%3) in ((0, 1), (1, 1), (1, 0)))
    src = [w for w in words if w & (1 << a) and not w & (1 << b)]
    return [index[w] for w in src], [index[w ^ (1 << a) ^ (1 << b)] for w in src]


def execute(state, sequence):
    state = state.copy()
    for a, b, t in sequence:
        if abs(t/h-round(t/h)) > 1e-12:
            assert {a, b} == {3, 4}  # only B has a variable port in this test
        i, j = pairs(a, b)
        x, y = state[i], state[j]
        c, s = np.cos(t), -1j*np.sin(t)
        state[i], state[j] = c*x+s*y, s*x+c*y
    return state


def x(b, t):
    return [(3*b, 3*b+1, t)]


def via(b, c, t):
    a = 3*b
    return [(a, c, -2*h), (c, a+1, t), (a, c, 2*h)]


def y(b, t):
    return via(b, 3*b+2, t)


def z(b, t):
    return x(b, -h) + y(b, t) + x(b, h)


def cx(c, b):
    return (z(b, h) + via(b, 3*c+1, -h) + y(b, h)
            + z(b, -h) + z(c, h))


def swap(a, b):
    return cx(a, b) + cx(b, a) + cx(a, b)


def cz(c, b):
    return y(b, h) + cx(c, b) + y(b, -h)


def dagger(steps):
    return [(a, b, -t) for a, b, t in reversed(steps)]


def embed(v):
    out = np.zeros((len(words),) + v.shape[1:], complex)
    out[logical] = v
    return out


def batches(v):
    state = v[logical].reshape(2, 2, 4)
    return [state[:, j] @ state[:, j].conj().T for j in range(2)]


def distance(v, w):
    return sum(abs(np.linalg.eigvalsh(a-b)).sum()
               for a, b in zip(batches(v), batches(w)))/2


def run():
    basis = embed(np.eye(16))
    # Check all columns at once, including arbitrary reference superpositions.
    route = swap(3, 2) + swap(2, 1)
    move = route + x(1, .31) + dagger(route)
    local = np.array([[np.cos(.31), -1j*np.sin(.31)],
                      [-1j*np.sin(.31), np.cos(.31)]])
    np.testing.assert_allclose(execute(basis, move), basis @ np.kron(np.eye(8), local),
                               atol=1e-12)

    # A,B,P,F respectively target, partner, accessible and archived flag.
    angle = np.arcsin(np.sqrt(1/3))
    split = z(1, -h) + x(1, angle) + z(1, h)
    prep = split + cx(1, 0) + y(2, h) + cx(2, 3)
    phase = cz(2, 1)
    ideal = np.kron([np.sqrt(2/3), 0, 0, np.sqrt(1/3)],
                    np.array([1, 0, 0, 1])/np.sqrt(2))
    base = execute(basis[:, 0], prep)
    assert abs(np.vdot(embed(ideal), base)) > 1-1e-12
    locked = execute(base, phase)
    ready = execute(locked, dagger(phase))
    np.testing.assert_allclose(ready, base, atol=1e-12)
    errors = []
    for query in [[], y(1, -h), x(1, h)]:
        goal = execute(base, query)
        errors.append([round(float(distance(execute(v, query), goal)), 10)
                       for v in (locked, ready)])
    np.testing.assert_allclose(errors, [[0, 0], [np.sqrt(2)/3, 0],
                                        [np.sqrt(2)/3, 0]], atol=1e-10)
    # A constrained three-word probability assignment, computed without Born inputs.
    n = 32
    rows = []
    e = np.eye(n+1)
    for i in range(n+1):
        for j in range(n-i+1):
            rows.append(e[i]+e[j]-e[i+j])
    rows.append(e[n])
    rhs = np.zeros(len(rows))
    rhs[-1] = 1
    solution, _, rank, _ = np.linalg.lstsq(rows, rhs, rcond=None)
    np.testing.assert_allclose(solution, np.arange(n+1)/n, atol=1e-12)
    assert rank == n+1
    return dict(round=2670, sector=len(words), logical_columns=16,
                routed_pulses=len(move), source_pulses=len(prep+phase),
                correction_pulses=len(phase), inaccessible_available_ZXY=errors,
                probability_grid_rank=int(rank))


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
    print(2670, hashlib.sha256(path.read_bytes()).hexdigest()[:12], result)
