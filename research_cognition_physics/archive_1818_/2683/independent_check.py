"""Physical reflections, unequal principal angles, and a recorded environment."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def same(a, b):
    assert np.linalg.norm(a-b) < 1e-10


def rounded(x):
    return 0. if abs(x) < 1e-10 else round(float(x), 10)


def reflector(v):
    same(v.conj().T @ v, np.eye(v.shape[1]))
    return 2*v@v.conj().T-np.eye(len(v))


def rx(t):
    return math.cos(t)*np.eye(2)-1j*math.sin(t)*np.array([[0., 1.], [1., 0.]])


def plane(values, rounds, wanted):
    u = rx(.61) @ np.diag([1., 1j])
    basis = rx(.23)
    h = basis @ np.diag(values) @ basis.conj().T
    h_perp = basis @ np.diag(np.sqrt(1-np.square(values))) @ basis.conj().T
    p = np.vstack((u@h, u@h_perp))
    q = np.eye(4,2)
    pair = reflector(p)@reflector(q)
    out = np.linalg.matrix_power(pair, rounds) @ p
    step = out-wanted*q@u
    # Eigenvalues of step^*step determine even the reference-assisted
    # worst vector error; the input does not have to be a basis state.
    amplitudes = (-1)**rounds*np.sin((2*rounds+1)*np.arcsin(values))
    expected = np.sqrt(max(0., np.max(2-2*wanted*amplitudes)))
    actual = np.linalg.norm(step, 2)
    same(actual, expected)
    overlap = q.conj().T@out
    same(overlap, u@basis@np.diag(amplitudes)@basis.conj().T)
    if rounds == 1 and wanted == -1:
        formula = max(math.sqrt(8*(s+1))*abs(s-.5) for s in values)
        same(actual, formula)
    return {"singular_values": list(map(rounded, values)), "rounds": rounds,
            "signed_target": wanted, "actual_full_error": rounded(actual),
            "transfer_probability_range": list(map(rounded,
                 (min(amplitudes**2), max(amplitudes**2))))}


def hidden_record():
    e0 = np.array([1., 0.])[:, None]
    eq = np.array([.5, math.sqrt(.75)])[:, None]
    u = rx(-.42)
    p = np.kron(np.eye(2), e0)
    q = np.kron(u.conj().T, eq)
    same(q.conj().T@p, .5*u)
    global_step = reflector(p)@reflector(q)@p
    same(global_step, -q@u)
    local = p.copy()
    success = np.linalg.svd(q.conj().T @ local, compute_uv=False)**2
    same(success, [.25, .25])
    target = -q@u
    record_1 = np.kron(np.eye(2), np.diag([0., 1.]))
    before = p.conj().T @ record_1 @ p
    after = target.conj().T @ record_1 @ target
    same(before, np.zeros_like(before))
    same(after, .75*np.eye(2))
    # Counterexample: two proposed route encodings can have identical
    # environmental marginals individually but unequal off-diagonal data.
    bell_plus = (np.eye(4)[:,0]+np.eye(4)[:,3])/math.sqrt(2)
    bell_minus = (np.eye(4)[:,0]-np.eye(4)[:,3])/math.sqrt(2)
    v = np.column_stack((bell_plus, bell_minus))
    w = np.column_stack((bell_plus, -bell_minus))
    held = np.kron(np.eye(2),np.diag([1., -1.]))
    first, last = v.conj().T@held@v, w.conj().T@held@w
    same(np.diag(first), np.diag(last))
    same(first[0,1]-last[0,1], 2.)
    return {"full_output_pass_if_record_unavailable": rounded(max(success)),
            "record_one_before_after": [rounded(before[0,0].real), rounded(after[0,0].real)],
            "off_diagonal_environment_matrix_difference": 2}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    cases = [plane([.5,.5],1,-1), plane([.487,.519],1,-1), plane([.3,.3],1,-1),
             plane([math.sin(math.pi/10)]*2,2,1), plane([math.sqrt(.75)]*2,1,-1)]
    report = dict(reflections=cases, inaccessible_record=hidden_record())
    data=(json.dumps(report,indent=2,allow_nan=False)+"\n").encode("utf-8")
    path=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)
        print(data.decode("utf-8"))
    print("2683 independent PASS",hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
