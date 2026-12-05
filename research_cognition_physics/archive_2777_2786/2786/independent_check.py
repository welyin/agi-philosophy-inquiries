"""Invariant two-body kinematics and an explicit record-register interference audit."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def inner(a, b):
    return a[0]*b[0] - np.dot(a[1:], b[1:])


def release(h, k, d, angle):
    # All entries use energy units (E,c p). Build an orthonormal tetrad only
    # from the incoming total. Determine outgoing COM energy using its scalar
    # product with the total; this also covers a non-cardinal third direction.
    total = np.array([h + d, k, 0.0])
    s = inner(total, total)
    m2 = (h - k)*(h + k)
    time_axis = total / math.sqrt(s)
    longitudinal = np.array([k, h+d, 0.0])/math.sqrt(s)
    transverse = np.array([0.0, 0.0, 1.0])
    energy_star = (s + m2 - d*d) / (2*math.sqrt(s))
    q_star = math.sqrt(energy_star**2 - m2)
    cargo = energy_star*time_axis + q_star*(math.cos(angle)*longitudinal + math.sin(angle)*transverse)
    target = total - cargo
    assert abs(inner(cargo, cargo) - m2) < 1e-10
    assert abs(inner(target, target) - d*d) < 1e-10
    return cargo, target


def record_probabilities():
    partial = np.array([[1, -1j], [-1j, 1]])/math.sqrt(2)
    first = partial[:, 0]
    result = {}
    for name, (write, undo_m, undo_e) in {
        "unmarked": (0, 0, 0), "preserve": (1, 0, 0),
        "erase_both": (1, 1, 1), "erase_visible": (1, 1, 0)
    }.items():
        joint = np.zeros((2, 4), dtype=complex)
        for direction in range(2):
            memory = direction * (2*(write^undo_m) + (write^undo_e))
            joint[direction, memory] = first[direction]
        reduced = joint @ joint.conj().T
        measured = partial @ reduced @ partial.conj().T
        result[name] = round(float(measured[1, 1].real), 12)
    assert list(result.values()) == [1, 0.5, 1, 0.5]
    return result


def run():
    here = Path(__file__).resolve().parent
    old = json.loads((here.parent / "2781" / "results.json").read_text(encoding="utf-8"))
    baseline = json.loads((here.parent / "2781" / "inputs.json").read_text(encoding="utf-8"))
    task = json.loads((here / "inputs.json").read_text(encoding="utf-8"))
    d = baseline["receiver_rest_energy"]
    beta = task["observer_velocity"]/baseline["null_speed"]
    moving = np.array([1.0, beta, 0.0])/math.sqrt(1-beta**2)
    audit = []
    for row in old["trials"]:
        h = row["cargo_energy_after"]
        k = baseline["null_speed"] * row["momentum_after"]
        x, x_target = release(h, k, d, 0.0)
        y, y_target = release(h, k, d, math.pi/2)
        assert np.allclose(x, [h, k, 0])
        assert np.allclose(y-x, x_target-y_target)
        cargo, target = release(h, k, d, math.pi/5)
        assert abs(inner(moving, cargo-x) + inner(moving, target-x_target)) < 1e-12
        changed_target = release(h, k, d+2, math.pi/2)[0]
        assert abs(changed_target[0]-y[0]) > 0.001
        audit.append({
            "trial": row["trial"],
            "transverse_cargo_energy": round(float(y[0]), 10),
            "moving_delta_energy": round(float(inner(moving, y-x)), 10),
            "transverse_cargo_energy_with_two_extra_rest_units": round(float(changed_target[0]), 10)
        })
    assert audit[-1]["transverse_cargo_energy"] == 29.25
    assert audit[-1]["moving_delta_energy"] == 4.125
    return {"trials": audit, "direction_y_probabilities": record_probabilities()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = run()
    target = Path(__file__).with_name("independent_results.json")
    if args.write:
        target.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    if args.check and json.loads(target.read_text(encoding="utf-8")) != values:
        raise SystemExit("independent scattering or record table differs")
    print(json.dumps(values, indent=2))
