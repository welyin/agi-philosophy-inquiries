"""Distinguishing the six real icosahedral lines across two separated qutrits."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def entropy(probabilities):
    return -sum(p * math.log(p) for p in probabilities if p > 0)


def calculate():
    golden = (1 + math.sqrt(5)) / 2
    axes = np.array([[0, 1, golden], [0, 1, -golden], [1, golden, 0],
                     [1, -golden, 0], [golden, 0, 1], [-golden, 0, 1]])
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    columns = np.stack([np.kron(u, u) for u in axes], axis=1)
    frame = columns @ columns.T
    values, modes = np.linalg.eigh(frame)
    values, modes = values[-6:], modes[:, -6:]
    assert np.allclose(values, [.8]*5+[2.])
    w = (modes / np.sqrt(values)) @ modes.T @ columns
    assert np.allclose(w.T @ w, np.eye(6))
    c = float(w[:, 0] @ columns[:, 0])
    y = (c/6) * (modes * np.sqrt(values)) @ modes.T
    dual_slack_floor = c * math.sqrt(.8) / 6
    least_schmidt = (math.sqrt(5)/2 - 1/math.sqrt(2))/3
    for v, ray in zip(columns.T, w.T):
        difference = modes.T @ (y - np.outer(v, v)/6) @ modes
        eigen = np.linalg.eigvalsh(difference)
        assert abs(eigen[0]) < 1e-13 and eigen[1] >= dual_slack_floor - 1e-13
        assert np.isclose(np.linalg.svd(ray.reshape(3, 3))[1][-1], least_schmidt)
    p_joint = c*c
    p_sep_bound = p_joint - 6*dual_slack_floor*least_schmidt**2
    local_success = 0.
    for a, direction in enumerate(axes):
        perpendicular = np.eye(3) - np.outer(direction, direction)
        effects = []
        for j, u in enumerate(axes):
            if j == a:
                effects.append(np.outer(u, u))
            else:
                v = perpendicular @ u
                effects.append(.4*np.outer(v, v)/np.dot(v, v))
        assert np.allclose(sum(effects), np.eye(3))
        for j, u in enumerate(axes):
            local_success += ((u @ direction)**2/2) * (u @ effects[j] @ u) / 6
    assert np.isclose(local_success, .66)
    for theta in np.linspace(0, math.pi/4, 33):
        x = np.array([math.cos(theta), 1j*math.sin(theta), 0])
        t = abs(x @ x)
        posterior = abs(axes @ x)**2/2
        conditional_state = (axes.T * posterior) @ axes
        eigen = np.linalg.eigvalsh(conditional_state)
        assert np.allclose(eigen, sorted([.2, (2+t)/5, (2-t)/5]))
        assert np.isclose(posterior @ posterior, (2+t*t)/10)
        assert entropy(posterior) - entropy(eigen) >= math.log(10/3)-entropy([.6,.2,.2])-1e-13
    h_two = math.log(6)-entropy(values/6)
    h_one_read = math.log(10/3)-entropy([.6,.2,.2])
    amplitude_ratio = 20.4  # Hanle Detection for Optical Clocks, text describing Fig. 5.
    return {name: round(float(value), 10) for name, value in {
        "round": 2356, "two_local_ports_constructive_success": local_success,
        "two_port_separable_success_upper": p_sep_bound, "joint_success": p_joint,
        "certified_success_gap": p_joint-p_sep_bound,
        "first_port_classical_second_quantum_conditional_entropy_nats_lower": h_one_read,
        "both_ports_quantum_conditional_entropy_nats": h_two,
        "conditional_erasure_work_increase_lower_in_kBT": h_one_read-h_two,
        "calcium_published_clock_signal_amplitude_ratio": amplitude_ratio,
        "calcium_clock_signal_amplitude_contrast": (amplitude_ratio-1)/(amplitude_ratio+1),
        "linear_polarization_mixture_holdout_over_weak_signal": (amplitude_ratio+1)/2
    }.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(calculate(), indent=2, allow_nan=False) + "\n").encode()
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        if payload != target.read_bytes():
            raise SystemExit("2356 independent mismatch")
    else:
        with target.open("xb") as handle:
            handle.write(payload)
    print("2356 independent", hashlib.sha256(payload).hexdigest()[:12])
