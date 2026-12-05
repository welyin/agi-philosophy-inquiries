"""Independent round 2423. The single marked crossing moves the unknown state into the timing system."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def tested_phase_packet(dimension, width):
    aperture = np.zeros(dimension)
    aperture[:width] = 1
    weights = abs(np.fft.fft(aperture)) ** 2 / (dimension * width)
    assert abs(weights.sum() - 1) < 2e-12
    assert abs(weights[0] - width / dimension) < 2e-12
    # Independent check against counting how many windows contain two chosen labels.
    coefficients = np.fft.fft(weights).real
    for shift in {0, 1, dimension // 2, dimension - 1}:
        count = max(0, width - shift) + max(0, width - (dimension - shift))
        assert abs(coefficients[shift] - count / width) < 2e-12
    fidelity = Fraction(width, dimension)
    return {"coherent_width": width, "best_Bell_fraction": str(fidelity),
            "best_half_diamond_distance": str(1 - fidelity)}


def coarse_bound(sizes, width):
    total = sum(sizes)
    return Fraction(sum(size * min(size, width) for size in sizes), total ** 2)


def run():
    previous = Path(__file__).resolve().parent.parent / "2420" / "results.json"
    old = json.loads(previous.read_text(encoding="utf-8"))
    d = old["shell_microstates"]
    four, six = old["four_six_counts"]
    h = old["stride_for_shape"]
    offsets = old["exact_shape_offsets"]
    assert d == four + six == h * offsets
    # Rotate the old cycle to have [0,four) four-faced and [four,d) six-faced.
    marks = [x for x in range(d) if x < four and (x + 1) % d >= four]
    assert marks == [four - 1]
    shifts = {(marks[0] - x) % d for x in range(d)}
    assert len(shifts) == d
    threshold = math.ceil(Fraction(99, 100) * d)
    widths = [1, offsets, h, 65536, threshold, d]
    finite_checks = [tested_phase_packet(d, m) for m in widths]
    for small_d in (3, 7, 11):
        for width in range(1, small_d + 1):
            tested_phase_packet(small_d, width)
    trials_for_one = math.ceil(math.log(0.05) / math.log1p(-1 / d))
    assert (1 - 1 / d) ** trials_for_one <= 0.05 < (1 - 1 / d) ** (trials_for_one - 1)
    detection = Fraction(9, 10)
    false_rate = Fraction(1, 100000)
    purity = detection / (detection + (d - 1) * false_rate)
    return {
        "old_route": {"dimension": d, "four_six": [four, six], "one_marked_edge": True,
                      "per_trial_true_mark": str(Fraction(1, d))},
        "compressed_channel_all_inputs": finite_checks,
        "finite_examples_public_coarse_time_tag_even_with_full_coherent_link": {
            "j_mod_117": str(coarse_bound([h] * offsets, d)),
            "j_mod_969": str(coarse_bound([offsets] * h, d)),
            "j_mod_117_plus_only_117_dimensional_quantum_link": str(coarse_bound([h] * offsets, offsets)),
        },
        "global_average_Bell_if_only_true_mark_classically_measured_and_all_others_ideal":
            str(1 - Fraction(1, d) * (1 - Fraction(1, d))),
        "acceptance_with_true_efficiency_0.9": {
            "max_false_rate_for_90_percent_purity": str(detection / (9 * (d - 1))),
            "max_false_rate_for_99_percent_purity": str(detection / (99 * (d - 1))),
            "purity_at_false_rate_1e_minus_5": float(purity),
            "independent_ideal_starts_at_least_one_true_mark_95_percent": trials_for_one,
        },
        "finite_checks": "FFT weight normalization, off-diagonal aperture overlaps, all small-width channels verified",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    payload = (json.dumps(run(), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if args.check:
        if path.read_bytes() != payload:
            raise SystemExit("2423 independent results differ")
    else:
        with path.open("xb") as result:
            result.write(payload)
    print("2423 independent", hashlib.sha256(payload).hexdigest()[:12])
