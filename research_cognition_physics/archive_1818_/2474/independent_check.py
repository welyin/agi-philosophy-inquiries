"""Directly compare ordinary phase gain with recovery after any one located loss."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
A = (1, 0, 0, 1)  # outer arms excited
B = (0, 1, 1, 0)  # two middle arms excited


def rotation(high):
    a, b = np.sqrt([high, 1 - high])
    return np.array([[a, -b], [b, a]])


def evaluate(t):
    # Source and inaccessible partner come first; the following four axes are
    # the four two-path atoms. The source memory is explicitly retained.
    pops = [(1 + t) / 2, (1 - t) / 2]
    prepared = np.zeros((2,) * 6, complex)
    for source, prob in enumerate(pops):
        prepared[(source, source, *A)] = math.sqrt(prob / 2)
        prepared[(source, source, *B)] = math.sqrt((1 - prob) / 2)
    phases = np.array([1.0, 0.0])  # h_A - h_B = 1 angular unit
    def encoded(phi):
        out = prepared.copy()
        out[(slice(None), slice(None), *A)] *= np.exp(-1j * phi)
        return out
    def restored_cross(phi):
        states = []
        for prob in pops:
            r = rotation(prob)
            states.append(r.T @ (np.exp(-1j * phases * phi) * r[:, 0]))
        return np.vdot(states[1], states[0])
    step = 1e-5
    gain = -(restored_cross(step) - restored_cross(-step)).imag / (2 * step)
    np.testing.assert_allclose(gain, t, atol=1e-10)

    bell = np.eye(2).reshape(4) / np.sqrt(2)
    fidelities = []
    for lost in range(4):
        axis = 2 + lost
        reduced = []
        for phi in (0.0, 0.74):
            remaining = np.moveaxis(encoded(phi), axis, -1).reshape(-1, 2)
            reduced.append(remaining @ remaining.conj().T)
        np.testing.assert_allclose(reduced[0], reduced[1], atol=2e-14)
        # Keep the surviving source and trace its three now-redundant path labels.
        recovered = np.einsum("aibi->ab", reduced[0].reshape(4, 8, 4, 8))
        fidelities.append(float((bell.conj() @ recovered @ bell).real))
    expected = (1 + math.sqrt(max(0, 1 - t * t))) / 2
    np.testing.assert_allclose(fidelities, expected, atol=2e-14)
    return {"no_loss_first_order_gain": round(float(gain), 9),
            "fidelity_at_each_located_loss": [round(f, 9) for f in fidelities],
            "retained_phase_after_loss": 0.0}


def compute():
    positions = np.array([-1, 0, 0, 1])
    diff = np.array(A) - np.array(B)
    np.testing.assert_array_equal([sum(diff), positions @ diff], [0, 0])
    fractions = [0, 0.2, 0.6, 0.9, 1.0]
    return {"unit": "phase gap for noiseless (1,-2,1) readout; mobile probes use identical pulse sensitivities",
            "witnesses": [evaluate(t) for t in fractions],
            "maximum_no_loss_gain_if_every_loss_has_99pct_bell_recovery":
                round(2 * math.sqrt(0.01 * 0.99), 9),
            "some_loss_has_fidelity_at_most_at_90pct_gain": round((1 + math.sqrt(1 - 0.9 ** 2)) / 2, 9)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute()
    dump = (json.dumps(result, indent=2) + "\n").encode()
    out = HERE / "independent_results.json"
    if args.check:
        if result != json.loads(out.read_bytes()):
            raise SystemExit("Single-probe recovery or phase gain differs")
    else:
        out.write_bytes(dump)
    print(hashlib.sha256(dump).hexdigest()[:12])
