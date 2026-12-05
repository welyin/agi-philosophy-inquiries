"""Independently resolve every time slot of the twice-delayed exchange."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NB = np.diag([0.0, 1.0, 0.0, 1.0])


def pulse(angle, phase):
    key = np.array([[0, np.exp(1j * phase)], [np.exp(-1j * phase), 0]])
    gate = np.eye(4, dtype=complex)
    gate[1:3, 1:3] = np.eye(2) * math.cos(angle) - 1j * math.sin(angle) * key
    return gate


def time_kraus(psi, gate, sign):
    rows = np.arange(4)[:, None] % 2
    cols = np.arange(4)[None, :] % 2
    delay = 1 + sign * (rows - cols)
    padded = np.pad(psi, (2, 2))
    maps = [gate * padded[time + 2 - delay] for time in range(len(psi) + 2)]
    assert np.allclose(sum(m.conj().T @ m for m in maps), np.eye(4))
    return maps


def choi(maps):
    return sum(np.outer(m.flatten(), m.flatten().conj()) for m in maps)


def measure(psi, gate, rho, sign):
    maps = time_kraus(psi, gate, sign)
    density = [k @ rho @ k.conj().T for k in maps]
    total = sum(density)
    ret = sum(t * np.trace(p).real for t, p in enumerate(density))
    launch = np.dot(np.arange(len(psi)), abs(psi)**2)
    centered = ret - launch - 1
    qb = np.trace(NB @ (total - rho)).real
    assert abs(centered - sign * qb) < 1e-12
    return choi(maps), centered, qb


def time_overlap(psi):
    return np.vdot(psi[1:], psi[:-1])


def evaluate():
    n = 9
    rng = np.random.default_rng(2734)
    complex_pulses = 0
    real_pairs = 0
    for width in range(1, n + 1):
        for is_real in [True, False]:
            psi = rng.normal(size=width).astype(complex)
            if not is_real:
                psi += 1j * rng.normal(size=width)
            psi /= np.linalg.norm(psi)
            gamma = abs(time_overlap(psi))
            index = np.arange(width)
            variance = abs(psi) ** 2 @ (index - (abs(psi) ** 2 @ index)) ** 2
            assert gamma**2 <= 4 * variance * (1 - gamma**2) + 1e-12
            arr = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
            rho = arr @ arr.conj().T
            rho /= np.trace(rho)
            gate = pulse(rng.uniform(0.1, 1.1), rng.uniform(-2, 2))
            plus, _, _ = measure(psi, gate, rho, 1)
            minus, _, _ = measure(psi, gate, rho, -1)
            if is_real:
                assert np.allclose(plus, minus)
                real_pairs += 1
            else:
                complex_pulses += 1
    psi = np.array([1, 1j]) / math.sqrt(2)
    r, q = 0.18, 0.35
    rho = np.diag([1-2*q, q, q, 0]).astype(complex)
    rho[1, 2] = rho[2, 1] = r
    gate = pulse(math.pi / 4, 0.0)
    plus, dp, qp = measure(psi, gate, rho, 1)
    minus, dm, qm = measure(psi, gate, rho, -1)
    assert abs(dp + r/2) < 1e-12 and abs(dm + r/2) < 1e-12
    assert abs(qp + r/2) < 1e-12 and abs(qm - r/2) < 1e-12
    assert np.linalg.norm(plus - minus) > 0.1
    g = 0.9
    return {"round": 2734, "real_pulse_full_channels_compared": real_pairs,
            "additional_complex_pulses": complex_pulses,
            "complex_two_bin_relative_phase": "pi/2",
            "complex_two_bin_centered_flight_shifts": [round(dp, 10), round(dm, 10)],
            "complex_two_bin_material_changes": [round(qp, 10), round(qm, 10)],
            "std_dev_ticks_needed_for_abs_overlap_point_nine_at_least":
                round(g / (2 * math.sqrt(1 - g * g)), 10)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(evaluate(), indent=2) + "\n").encode()
    path = HERE / "independent_results.json"
    if args.check:
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)
    print("2734 independent verified", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
