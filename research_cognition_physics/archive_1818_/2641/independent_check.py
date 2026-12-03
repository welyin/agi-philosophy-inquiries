"""Bounded aperture probability for a compactly supported nonlinear pump."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def transfer(rate, dt):
    x = rate * dt
    if rate == 0:
        return np.array([[1., dt], [0., 1.]])
    return np.array([[math.cosh(x), math.sinh(x) / rate],
                     [rate * math.sinh(x), math.cosh(x)]])


def bounds(strength, n=2048):
    duration, sigma, gamma, radius, port = 2., .7, .65, 26., 1.2
    omega_low, omega_high = 2.95, 3.05
    grid = np.arange(n + 1) / n
    h = 64 * grid ** 3 * (1 - grid) ** 3
    rate = math.sqrt(strength) * gamma
    low = np.eye(2)
    high = np.eye(2)
    for left, right in zip(h, h[1:]):
        low = transfer(rate * min(left, right), duration / n) @ low
        high = transfer(rate * max(left, right), duration / n) @ high
    def variance(mat, omega):
        return (sigma * mat[0, 0]) ** 2 + (mat[0, 1] / (2 * omega * sigma)) ** 2
    def probability(var):
        return -math.expm1(-port ** 2 / (2 * var))
    maxvar = variance(transfer(rate, duration), omega_low)
    x = radius ** 2 / (2 * maxvar)
    wave_error = strength * omega_high * 10 * gamma ** 2 * duration * maxvar * math.sqrt(
        (x ** 2 + 2 * x + 2) * math.exp(-x))
    # Positive transfer matrices on each monotonic half give an analytic enclosure.
    # Outward slack exceeds ordinary rounding and is separately probed at half resolution.
    interval = [probability(variance(high, omega_low)) - wave_error - 1e-8,
                probability(variance(low, omega_high)) + wave_error + 1e-8]
    return interval, wave_error


def run():
    out = {"frequency_band": [2.95, 3.05]}
    for strength in (1., 2.25):
        interval, wave_error = bounds(strength)
        coarse, _ = bounds(strength, 1024)
        assert coarse[0] <= interval[0] <= interval[1] <= coarse[1]
        assert wave_error < 1e-6
        out[str(strength)] = {"probability_bounds": [round(x, 8) for x in interval],
                              "wave_error": float(f"{wave_error:.4g}")}
    gap = out["1.0"]["probability_bounds"][0] - out["2.25"]["probability_bounds"][1]
    assert gap > .05
    out["minimum_readout_gap"] = round(gap, 7)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = run()
    path = HERE / "independent_results.json"
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("2641 independent", hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
