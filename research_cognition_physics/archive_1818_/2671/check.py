"""2671. Real oscillator state updated in physical word coordinates."""
import argparse
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("chain", root / "2670" / "check.py")
chain = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chain)
rng = np.random.default_rng(2671)
frame, _ = np.linalg.qr(rng.normal(size=(5, 5)))
v = frame[:, 0]
rate = 1.7
raw = np.zeros((5, 5))
for j, value in [(0, rate), (2, .87)]:
    raw[j, j+1] = value
    raw[j+1, j] = -value
generator = frame @ raw @ frame.T
w = -generator @ v / rate


@lru_cache(None)
def flow_parts(t):
    # Real series for exp((t/rate)*L), split into even and odd powers.
    term = np.eye(5)
    even = term.copy()
    odd = np.zeros_like(even)
    for n in range(1, 60):
        term = term @ generator * (t / (rate*n))
        if n % 2:
            odd += term
        else:
            even += term
    return even, odd


def evolve(state, pulses):
    state = state.copy()
    for a, b, t in pulses:
        i, j = chain.pairs(a, b)
        x, y = state[i], state[j]
        even, odd = flow_parts(t)
        state[i] = x @ even.T + y @ odd.T
        state[j] = y @ even.T + x @ odd.T
    return state


def close(x, y):
    np.testing.assert_allclose(x, y, atol=2e-12, rtol=0)


def decode(state):
    real = state @ v
    imag = state @ w
    close(state, np.outer(real, v) + np.outer(imag, w))
    return real + 1j*imag


def run():
    h = chain.h
    ket = np.eye(16)[0]
    init = np.zeros((len(chain.words), 5))
    init[chain.logical[0]] = v
    close(generator @ w, rate*v)
    # Independent actions with a single common real direction.
    left = chain.y(0, h)
    right = chain.x(1, .37)
    state = evolve(init, left + right)
    close(state, evolve(init, right + left))
    expected = np.kron(np.array([1, 1])/np.sqrt(2),
                       [np.cos(.37), -1j*np.sin(.37)])
    close(decode(state)[chain.logical], np.kron(expected, [1, 0, 0, 0]))

    # Test equal noisy maps on one half of a full-Schmidt pair.
    bell = left + chain.cx(0, 1)
    pair = evolve(init, bell)
    noisy = [chain.cx(1, 2), chain.y(2, h) + chain.cz(2, 1)]
    for steps in noisy:
        coeff = decode(evolve(pair, steps))[chain.logical].reshape(4, 4)
        close(coeff @ coeff.conj().T, np.diag([.5, 0, 0, .5]))

    angle = np.arcsin(np.sqrt(1/3))
    split = chain.z(1, -h) + chain.x(1, angle) + chain.z(1, h)
    prep = split + chain.cx(1, 0) + chain.y(2, h) + chain.cx(2, 3)
    phase = chain.cz(2, 1)
    procedure = prep + phase + chain.dagger(phase) + chain.x(1, h)
    state = evolve(init, procedure)
    coeff = decode(state)
    close(coeff, chain.execute(chain.embed(ket), procedure))
    for branch, sign in zip(chain.batches(coeff), [-1, 1]):
        target = np.array([np.sqrt(2/3), sign*1j*np.sqrt(1/3)])
        close(branch, np.outer(target, target.conj())/2)
    close(np.sum(state*state, axis=1), abs(coeff)**2)

    # Same norm-preserving reciprocal exchange with a two-rate initial word.
    mixed = (v+frame[:, 2])/np.sqrt(2)
    orbit = np.column_stack([np.linalg.matrix_power(generator, n) @ mixed
                             for n in range(5)])
    assert np.linalg.matrix_rank(orbit) == 4
    return dict(round=2671, seed_space=5, physical_words=len(init),
                single_rate_rank=int(np.linalg.matrix_rank([v, w])),
                two_rate_rank=int(np.linalg.matrix_rank(orbit)),
                equivalent_noisy_realizations=len(noisy),
                closed_source_and_read_pulses=len(procedure), tolerance=2e-12)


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
    print(2671, hashlib.sha256(path.read_bytes()).hexdigest()[:12], result)
