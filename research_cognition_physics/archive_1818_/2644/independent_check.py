"""Reconstruct two signed complex harmonics from finite two-species screen pixels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
FILE = HERE / "independent_results.json"


def pixel_coefficient(harmonic, amplitude, offsets, weights, bins=(24, 48)):
    modes = np.array([1, 2]) * harmonic
    assert np.all(np.array(bins) > 4 * modes)
    angular = [(np.arange(n) + 0.5) * (2 * np.pi / n) for n in bins]
    phase = 2 * (modes[0] * angular[0][:, None] - modes[1] * angular[1][None, :])
    pixel_factor = np.prod(np.sinc(2 * modes / np.array(bins)))
    pmf = np.zeros_like(phase)
    for (dg, dy), w in zip(offsets, weights):
        shift = 2 * (modes[0] * dg - modes[1] * dy)
        pmf += w * (1 + pixel_factor * np.real(amplitude * np.exp(1j * (shift - phase))) / 2)
    pmf /= np.prod(bins)
    assert pmf.min() >= 0 and np.isclose(pmf.sum(), 1)
    return np.sum(pmf * np.exp(1j * phase)) * 4 / pixel_factor


def closure(c):
    return c[0] ** 2 * np.conj(c[1])


def numbers(x):
    return np.round(np.asarray(x), 10).tolist()


def joint_harmonics(k, offsets, weights):
    return [pixel_coefficient(h, k, offsets, weights) for h in (1, 2)]


def calculate():
    k = -0.94 + 0.2j
    baseline = joint_harmonics(1, [(0.31, -0.14)], [1])
    update = joint_harmonics(k, [(-0.38, 0.41)], [1])
    actual = closure(update) * np.conj(closure(baseline))
    assert np.isclose(actual, abs(k) ** 2 * k)

    two_zones = joint_harmonics(1, [(np.pi/6, 0), (-np.pi/6, 0)], [0.5, 0.5])
    assert np.allclose(two_zones, [0.5, -0.5]) and np.isclose(closure(two_zones), -1/8)
    separated_zones = [pixel_coefficient(h, 1, [(np.pi / (2 * h), 0)], [1]) for h in (1, 2)]
    assert np.allclose(separated_zones, [-1, -1])
    rng = np.random.default_rng(2644)
    for _ in range(800):
        phases = np.exp(2j * np.pi * rng.random(7))
        probabilities = rng.dirichlet(np.ones(7))
        first = probabilities @ phases
        second = probabilities @ (phases ** 2)
        assert abs(second - first ** 2) <= 1 - abs(first) ** 2 + 1e-12
        assert closure((first, second)).real >= -0.125 - 1e-12
    eps = 0.06
    error = (1 + eps) ** 3 - 1
    update_limit = -(1 - 2 * .04) ** 3
    assert update_limit + error < -0.125 - error
    prep = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    assert prep["harmonics"] == [1, 2] and prep["bins"] == [12, 16]
    return {"round": 2644, "coarse_and_doubled_orders": [[1, 2], [2, 4]],
            "bins": [24, 48], "original_second_screen_doubled_aliases": 16 == 4 * 4,
            "rigid_baseline_closure": numbers(closure(baseline).real),
            "imperfect_flip_on_off_product": numbers([actual.real, actual.imag]),
            "common_two_zone_moments": numbers(np.real(two_zones)),
            "saturated_old_closure": numbers(closure(two_zones).real),
            "mode_selective_old_moments": numbers(np.real(separated_zones)),
            "uniform_complex_error_per_normalized_harmonic": eps,
            "closure_error_with_calibrated_phase": numbers(error),
            "updated_upper_allowing_error": numbers(update_limit + error),
            "stale_lower_allowing_error": numbers(-0.125 - error),
            "separation": numbers(-0.125 - update_limit - 2 * error)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opt = parser.parse_args()
    data = calculate()
    raw = (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    if opt.check:
        assert json.loads(FILE.read_text(encoding="utf-8")) == data
    else:
        FILE.write_bytes(raw)
    print("2644 independent", hashlib.sha256(raw).hexdigest()[:12])
