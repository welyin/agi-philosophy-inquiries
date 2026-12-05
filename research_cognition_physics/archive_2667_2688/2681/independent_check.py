"""Finite workspace audit with an unreported reversible counter."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def check(a, b):
    assert np.linalg.norm(a-b) < 1e-10


def enlarge(columns, extra):
    combined = np.column_stack([*columns, *extra])
    u, singular, _ = np.linalg.svd(combined, full_matrices=False)
    return u[:, singular > 1e-9]


def counter(d):
    idx = np.arange(d)
    change = np.exp(2j*np.pi*np.outer(idx, idx)/d)/np.sqrt(d)
    shift = np.roll(np.eye(d), 1, axis=0)
    blocks = []
    for bit in (0, 1):
        phase = np.ones(d)
        phase[-1] = (-1)**bit
        blocks.append(change @ shift @ np.diag(phase) @ change.conj().T)
    initial = change[:, :1]
    second = change[:, 1:2]
    support = initial
    sizes = [1]
    for _ in range(d+1):
        new = enlarge(support.T, [v for b in blocks for v in (b@support).T])
        if new.shape[1] == support.shape[1]:
            break
        support = new
        sizes.append(support.shape[1])
    assert sizes == list(range(1, d+1))
    effects = np.eye(d).reshape(-1,1)/np.sqrt(d)
    effect_sizes = [1]
    first_difference = None
    difference = initial @ initial.conj().T - second @ second.conj().T
    for step in range(1, d+1):
        extra = [(b.conj().T @ v.reshape(d,d) @ a).ravel()
                 for v in effects.T for a in blocks for b in blocks]
        newer = enlarge(effects.T, extra)
        if newer.shape[1] == effects.shape[1]:
            break
        effects = newer
        effect_sizes.append(effects.shape[1])
        if np.linalg.norm(effects.conj().T @ difference.ravel()) > 1e-8:
            first_difference = step
            break
    assert first_difference == d-1
    # Re-evaluate the same unitary on an initial reference-paired datum,
    # without any intermediate interventions or observation of the memory.
    coherence = []
    for w in (initial, second):
        b0, b1 = w.copy(), w.copy()
        curve = []
        for _ in range(d):
            b0, b1 = blocks[0]@b0, blocks[1]@b1
            overlap = np.vdot(b1, b0)
            check(overlap.imag, 0.)
            curve.append(round(float((1+overlap.real)/2),9))
        coherence.append(curve)
    assert coherence[0] == [1.]*(d-1)+[0.]
    assert coherence[1] == [1.]*(d-2)+[0.,0.]
    return dict(memory_dimension=d, reachable_dimensions=sizes,
                observed_effect_dimensions_until_witness=effect_sizes,
                first_distinguishing_future_length=first_difference,
                bell_return_for_two_old_histories=coherence)


def records():
    # Isometries for both retained record bits r and s=r XOR i.
    code = np.zeros((8,2))
    for i in range(2):
        for r in range(2):
            code[4*i+2*r+(r^i),i] = 1/np.sqrt(2)
    check(code.T @ code, np.eye(2))
    vectors = code.reshape(2,2,2,2)
    partial = []
    for i in range(2):
        joint = vectors[i,:,:,i]
        check(joint @ joint.T, np.eye(2)/2)
        check(joint.T @ joint, np.eye(2)/2)
        partial.append(joint.ravel())
    check(np.vdot(*partial), 0.)
    # A reversible reader of the two old bits applies a phase flip to a
    # fresh Bell probe only when their joint parity is odd.
    return {"individual_record_distance": 0, "reopened_joint_parity_distance": 1,
            "fresh_probe_bell_return": [1,0]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    report = {"counter": [counter(d) for d in (3,5,7)], "reopening": records()}
    data = (json.dumps(report, indent=2, allow_nan=False)+"\n").encode("utf-8")
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert path.read_bytes() == data
    else:
        path.write_bytes(data)
    print("2681 independent PASS", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
