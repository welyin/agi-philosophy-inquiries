"""Two-resonator coherence and clock-marking tests, using the independent data below."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = dict(shifts_MHz=[-1.034, -1.598], shift_widths_MHz=[0.012, 0.010],
            frequencies_MHz=[2053, 2339], Bell_fidelity=0.57, fidelity_width=0.02,
            purity=0.46, purity_width=0.02, wait_us=0.90, pump_levels=8,
            pure_dephasing_us=[1.4, 13.0])


def contrast_bound(f, p):
    return max(0.0, 2 * f - 1.0, f - math.sqrt(max(0.0, p - f * f)))


def visibility(delta, time, mid_flip):
    # Path phases in a rotating frame. Clock basis is (g,e).
    clock_x = np.array([[0, 1], [1, 0]])
    mix = np.full(2, 1 / np.sqrt(2))
    paths = []
    for frequency in [0, delta]:
        half = np.diag([1, np.exp(-1j * np.pi * frequency * time)])
        paths.append(half @ (clock_x if mid_flip else np.eye(2)) @ half @ mix)
    return abs(np.vdot(*paths))


def evaluate():
    f, p = DATA["Bell_fidelity"], DATA["purity"]
    delta = abs(np.diff(DATA["shifts_MHz"])[0])
    width = sum(DATA["shift_widths_MHz"])
    t = DATA["wait_us"]
    box = [delta - width, delta + width]
    echo = visibility(delta, t, True)
    direct = visibility(delta, t, False)
    assert np.isclose(direct, abs(math.cos(math.pi * delta * t))) and np.isclose(echo, 1)
    pulse_range = [visibility(d, t, False) for d in box]
    pulse_range.append(0 if box[0] <= 1 / (2 * t) <= box[1] else direct)
    c = contrast_bound(f, p)
    block = np.array([[(2 * f - c) / 2, c / 2], [c / 2, (2 * f - c) / 2]])
    assert np.isclose(np.sum(block ** 2), p) and np.linalg.eigvalsh(block).min() >= 0
    rates = 1 / np.array(DATA["pure_dephasing_us"])
    damping = [math.exp(-t * (rates.sum() - 2 * rho * math.sqrt(np.prod(rates))))
               for rho in (-1, 0, 1)]
    levels = DATA["pump_levels"]
    anchor = np.r_[0, np.ones(levels), 0] / math.sqrt(levels)
    overlap = float(anchor @ np.roll(anchor, 1))
    assert np.isclose(overlap, 1 - 1 / levels)
    return dict(data=DATA, balanced_port_contrast_lower=round(c, 8),
                conservative_box_contrast_lower=round(contrast_bound(f - DATA["fidelity_width"],
                                                                      p + DATA["purity_width"]), 8),
                first_mark_time_us=round(1 / (2 * delta), 8),
                mark_time_box_us=[round(1 / (2 * d), 8) for d in reversed(box)],
                first_revival_us=round(1 / delta, 8), direct_to_echo_ratio=round(direct / echo, 8),
                ratio_box=[round(v, 8) for v in [min(pulse_range), max(pulse_range)]],
                phase_noise_contrast_for_correlations_minus_zero_plus=np.round(damping, 8).tolist(),
                reference_overlap=round(overlap, 8),
                work_quantum_J=6.62607015e-34 * 1e6 * int(np.diff(DATA["frequencies_MHz"])[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = HERE / "independent_results.json"
    result = evaluate()
    if args.check:
        assert result == json.loads(output.read_text(encoding="utf-8"))
        print("3227 independent OK")
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
