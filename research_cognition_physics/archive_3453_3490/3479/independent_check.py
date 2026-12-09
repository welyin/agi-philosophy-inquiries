"""Three finite references, two receiver paths. Units: hbar = Delta = 1."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE / "independent_results.json"
I = np.eye(8)
BITS = (np.arange(8)[:, None] >> np.arange(3)) & 1
WEIGHT = BITS.sum(axis=1)
BAD = (WEIGHT == 1) | (WEIGHT == 2)
X = [I[np.arange(8) ^ (1 << i)] for i in range(3)]
TAG = np.diag(BITS[:, 0])
RATES = (1 + 2 * BITS) / 3
PHASE = np.exp(-1j * (3 * math.pi / 2) * RATES)
DARK = abs((PHASE[:, 0] - PHASE[:, 1]) / 2) ** 2


def propagate(h, initial, t):
    e, u = np.linalg.eigh(h)
    return u @ (np.exp(-1j * t * e) * (u.T.conj() @ initial))


def read(state):
    p = abs(state) ** 2
    leak = float(p[BAD].sum())
    dark = float(p @ DARK)
    assert abs(dark - 2 * leak / 3) < 1e-9
    return dict(low=float(p[0]), high=float(p[7]), leak=leak,
                first_high=float(p @ BITS[:, 0]), receiver_dark=dark)


def sample(g):
    delta = 1.0
    z = 2 * BITS - 1
    cost = sum(1 - z[:, i] * z[:, j] for i, j in [(0, 1), (1, 2), (2, 0)])
    h = np.diag(delta * cost / 4) + g * sum(X)
    d1 = (WEIGHT == 1) / np.sqrt(3)
    d2 = (WEIGHT == 2) / np.sqrt(3)
    es, ws, ds, lower = [], [], [], []
    for sign in [1, -1]:
        d = delta + sign * 2 * g
        root = math.sqrt(d*d + 12*g*g)
        e = -6*g*g / (d + root)
        w = (1 - d / root) / 2
        c = (I[0] + sign * I[7]) / math.sqrt(2)
        defect = (d1 + sign * d2) / math.sqrt(2)
        vec = math.sqrt(1-w) * c - math.sqrt(w) * defect
        assert np.max(abs(h @ vec - e * vec)) < 1e-14
        es.append(e)
        ws.append(w)
        ds.append(d)
        lower.append(vec)
    gap = es[0] - es[1]
    time = math.pi / gap
    initial = sum(lower) / math.sqrt(2)
    final = propagate(h, initial, time)
    midpoint = propagate(h, initial, time/2)
    start, middle, end = map(read, [initial, midpoint, final])
    leak = sum(ws) / 2
    for item in [start, middle, end]:
        assert abs(item["leak"] - leak) < 1e-11
    assert abs(start["low"] - end["high"]) < 1e-11
    assert abs(middle["first_high"] - .5) < 1e-11
    # Midpoint is the maximum derivative of the tag on the dressed orbit.
    comm = 1j * (h @ TAG - TAG @ h)
    measured_rate = float(np.vdot(midpoint, comm @ midpoint).real)
    delta_tag = end["first_high"] - start["first_high"]
    assert abs(measured_rate - gap * delta_tag / 2) < 1e-11
    bound = g * (2 * math.sqrt(leak * (1-leak)) + leak)
    assert measured_rate <= bound
    ub = sum(12*g*g / (d*d + 12*g*g) for d in ds) / 2
    bare_end = read(propagate(h, I[0], time))
    bare_mid = read(propagate(h, I[0], time/2))
    for t, item in [(time, bare_end), (time/2, bare_mid)]:
        predicted = sum(12*g*g/(d*d+12*g*g)*math.sin(t*math.sqrt(d*d+12*g*g)/2)**2
                        for d in ds) / 2
        assert abs(predicted - item["leak"]) < 1e-10
        assert item["leak"] <= ub + 1e-12
    return dict(g=g, gap=gap, gap_over_leading=gap/(12*g**3), time=time,
                dressed_start=start, dressed_mid=middle, dressed_end=end,
                max_tag_derivative=measured_rate, tag_derivative_bound=bound,
                minimum_time_from_bound=delta_tag/bound,
                bare_mid=bare_mid, bare_end=bare_end, bare_leak_upper_all_times=ub)


def controls():
    g = .08
    T = math.pi/(2*g)
    hh = [g*sum(X), g*X[0] @ X[1] @ X[2]]
    entries = []
    for h in hh:
        entries.append(dict(mid=read(propagate(h, I[0], T/2)),
                            end=read(propagate(h, I[0], T))))
    assert abs(entries[0]["mid"]["leak"] - .75) < 1e-12
    assert abs(entries[0]["mid"]["receiver_dark"] - .5) < 1e-12
    assert entries[1]["mid"]["leak"] < 1e-12
    assert all(abs(e["end"]["high"] - 1) < 1e-12 for e in entries)
    return dict(g=g, T=T, free_local=entries[0], full_support=entries[1])


def compare(left, right):
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(compare(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(compare(a, b) for a, b in zip(left, right))
    return math.isclose(left, right, abs_tol=2e-10, rel_tol=2e-9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = dict(delta=1., spin=1.5, rates=[1/3, 1.], receiver_omega_times_t=3*math.pi/2,
                samples=[sample(g) for g in [.04, .08, .12]], controls=controls())
    if args.check:
        if not compare(data, json.loads(OUT.read_text(encoding="utf-8"))):
            raise SystemExit("independent results mismatch")
        print("3479 independent check passed")
    else:
        OUT.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
