"""Two retained fermionic markers during a finite contact-and-return cycle."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "independent_results.json"


def compute(cfg):
    readouts = {}
    dwell = np.pi / 1040  # One common clock, calibrated on the middle device.
    for entry in cfg["groups"]:
        b, delta = entry["single_capture_energy"], entry["ligand_detuning"]
        g = np.sqrt(b * (b + delta))
        far = np.diag([0.0, 0.0, delta, delta])
        near = far.copy()
        for sender in (0, 1):
            far[sender, sender + 2] = far[sender + 2, sender] = g
            near[sender, 2] = near[2, sender] = g
        ef, vf = np.linalg.eigh(far)
        en, vn = np.linalg.eigh(near)
        occupied = vf[:, :2]
        after = vn @ (np.exp(-1j * dwell * en)[:, None] * (vn.T @ occupied))
        far_initial = sum(ef[:2])
        switched = np.trace(occupied.T @ near @ occupied).real
        final = np.trace(after.conj().T @ far @ after).real
        static = sum(en[:2]) - far_initial
        fidelity = abs(np.linalg.det(occupied.T @ after)) ** 2
        assert switched >= sum(en[:2]) and final >= far_initial - 1e-9
        assert abs(np.linalg.norm(after[3])**2 - np.linalg.norm(occupied[3])**2) < 1e-10
        expected_work = 2 * g**2 / (delta + 2*b)
        np.testing.assert_allclose(switched - far_initial, expected_work)
        readouts[f"b{b}_D{delta}"] = dict(
            dwell=float(dwell), static_cost=float(static),
            contact_work=expected_work, return_work=final - switched,
            total_work=final - far_initial, pair_return_probability=fidelity,
            detached_receiver_occupation=float(np.linalg.norm(after[3])**2))
    return readouts

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
