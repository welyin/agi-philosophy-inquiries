"""An all-mode Dirichlet line yields a causal closed displacement and a nonzero phase."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def calculate(cutoff):
    # L=c=1, all pulses triangular and normalized. sinc uses sin(pi*x)/(pi*x).
    n = np.arange(1, cutoff + 1, dtype=float)
    omega = math.pi * n
    width_space, width_time = .02, .02
    centers = [.30, .55]
    delay = .35
    spatial = np.sinc(n * width_space / 2) ** 2
    temporal = np.sinc(n * width_time / 2) ** 2
    f_a, f_b = [math.sqrt(2) * np.sin(omega*x) * spatial for x in centers]
    angle_kernel = np.dot(f_a*f_b, np.sin(omega*delay) * temporal ** 2 / omega)
    # All infinite-mode remainder terms dominated by const / n^9.
    error = ((2 / (math.pi * width_space)) ** 4 * (2 / (math.pi * width_time)) ** 4
             / (4 * math.pi * cutoff ** 8))
    assert abs(angle_kernel - .5) < error + 3e-15
    # A solitary timing error in the cancelling A pulse; first-mode leakage alone suffices.
    g = math.sqrt(math.pi / 2)
    first_vacuum_quanta = (g * f_a[0] * temporal[0]) ** 2 / (2*omega[0]) * (
        4 * math.sin(omega[0]*.01 / 2) ** 2)
    assert first_vacuum_quanta > 0
    max_fundamental_displacement = abs(1 - np.exp(2j*omega[0]))
    assert max_fundamental_displacement < 1e-14
    return round(float(angle_kernel), 12), error, float(first_vacuum_quanta)


def run():
    length, delta = 1., .35
    gap, spatial_half, temporal_half = .25, .02, .02
    max_direct = gap + 2*spatial_half
    min_reflection = min(.30+.55, 2*length-.30-.55) - 2*spatial_half
    assert delta - 2*temporal_half > max_direct
    assert delta + 2*temporal_half < min_reflection
    old, _, _ = calculate(512)
    value, bound, leak = calculate(1024)
    assert old == value == .5
    gate_angle = math.pi * value / 2
    logical_output = np.exp(1j * gate_angle * np.outer([1.,-1.],[1.,-1.])) / 2
    assert np.allclose(np.linalg.svd(logical_output, compute_uv=False), [1/math.sqrt(2)]*2)
    return {"causal_kernel": value, "mode_remainder_bound_1024": bound,
            "direct_timelike_margin": round(delta - 2*temporal_half - max_direct, 10),
            "first_reflection_margin":round(min_reflection - (delta + 2*temporal_half), 10),
            "entangling_angle_radians": round(gate_angle, 12), "whole_line_free_return_time": 4.0,
            "timing_error_point_zero_one_first_mode_vacuum_quanta":round(leak, 12),
            "timing_error_point_zero_one_exact_return":False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run()
    path = HERE / "independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == data
    else:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("2652 independent", hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12])
