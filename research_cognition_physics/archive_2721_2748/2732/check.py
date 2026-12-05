"""Independent-time exposure sampled on the same energy-conserving doublet."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def loss_envelope(s):
    if abs(s) < 1e-4:
        return s ** 2 / 3 - s ** 4 / 15
    return 0.5 - math.sin(2 * s) / (4 * s)


def upper_radius(loss):
    threshold = 0.5 - 1 / (2 * math.pi)
    if not 0 <= loss < threshold:
        raise ValueError("loss outside the certified inverse branch")
    low, high = 0.0, math.pi / 2
    for _ in range(65):
        middle = (low + high) / 2
        if loss_envelope(middle) > loss:
            high = middle
        else:
            low = middle
    return high


def unitary(axis, angle):
    return np.cos(angle) * np.eye(2) - 1j * np.sin(angle) * np.einsum("i,ijk->jk", axis, PAULI)


def evaluate():
    h = np.array(SPEC["h"])
    scale = SPEC["exposure_window"] / SPEC["hbar"]
    size = np.linalg.norm(h)
    axis = h / size
    s = size * scale
    r, q = SPEC["r"], SPEC["q"]
    # Population imbalance from the two actual independent input occupations q +/- r.
    p = 2 * (q - (q + r) * (q - r))
    assert p >= 2 * r
    rho = [p * np.eye(2) / 2 + r * observable for observable in PAULI[:2]]
    expected = (1 + axis[2] ** 2) * loss_envelope(s)
    times, weights = np.polynomial.legendre.leggauss(48)
    mean = 0.0
    for t, w in zip((times + 1) / 2, weights / 2):
        gate = unitary(axis, s * t)
        for state, observable in zip(rho, PAULI[:2]):
            mean += w * np.trace(observable @ gate @ state @ gate.conj().T).real / 2
    assert np.isclose(expected, 1 - mean / (2 * r), atol=1e-12)
    assert upper_radius(expected) >= s - 1e-12

    rng = np.random.default_rng(SPEC["sample_seed"])
    count = SPEC["sample_runs"]
    phase = rng.integers(2, size=count)
    times = rng.random(count)
    projection = axis[phase] ** 2 + (1 - axis[phase] ** 2) * np.cos(2 * s * times)
    uniform = rng.random(count)
    read = np.where(uniform >= p, 0, np.where(uniform < (p + 2 * r * projection) / 2, 1, -1))
    error = math.sqrt(2 * math.log(1 / SPEC["alpha"]) / count) + SPEC["measurement_error"]
    plus = 1 - read.mean() / (2 * r) + error / (2 * r) + 2 * SPEC["timer_tv_error"]
    inferred = upper_radius(plus) / scale
    assert inferred >= size
    ham = np.einsum("i,ijk->jk", h, PAULI)
    largest = 0.0
    for _ in range(400):
        direction = rng.normal(size=3)
        gate = unitary(direction / np.linalg.norm(direction), rng.uniform(0, math.pi))
        for state in rho:
            work = np.trace(ham @ (gate @ state @ gate.conj().T - state)).real
            largest = max(largest, abs(work))
    assert largest <= 4 * r * size + 1e-12
    # A fixed time fails for all axes at integer half-turns of the spinor.
    for m in (1, 14, 519):
        gate = unitary(axis, m * math.pi)
        for state in rho:
            assert np.allclose(state, gate @ state @ gate.conj().T)
    return {key: round(float(value), 9) for key, value in {
        "actual_splitting_half_width": size, "theoretical_mean_loss": expected,
        "mean_loss_matrix_quadrature": 1 - mean / (2 * r),
        "measured_loss_upper_99pct": plus, "inferred_half_width_upper_99pct": inferred,
        "work_upper_prepared_pairs_99pct": 4 * r * inferred,
        "work_upper_all_inputs_99pct": 2 * inferred, "largest_simulated_prepared_work": largest,
        "fixed_tick_loss_at_pi": 0, "uniform_loss_at_pi_same_axis": (1 + axis[2] ** 2) / 2
    }.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps({"round": 2732, "outcome": evaluate()}, indent=2) + "\n").encode()
    dest = HERE / "results.json"
    if args.check:
        assert raw == dest.read_bytes()
    else:
        dest.write_bytes(raw)
    print("2732 verified", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
