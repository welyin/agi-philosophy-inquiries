"""Two-source acoustic interference from independent one-phonon calibrations."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def overlap_squared(time_ns, sigma1_ns, sigma2_ns, frequency_mhz=0., delay_ns=0.):
    def envelope(sigma, delay):
        return 1 / (2 * np.sqrt(sigma) * np.cosh((time_ns - delay) / (2 * sigma)))

    phase = np.exp(2j * np.pi * frequency_mhz * 1.e-3 * time_ns)
    amplitude = np.sum(envelope(sigma1_ns, 0.) * envelope(sigma2_ns, delay_ns) * phase)
    return float(abs(amplitude * (time_ns[1] - time_ns[0]))**2)


def fwhm(time_ns, width1, width2):
    half_peak = overlap_squared(time_ns, width1, width2) / 2
    left, right = 0., 20.
    for _ in range(43):
        mid = (left + right) / 2
        if overlap_squared(time_ns, width1, width2, mid) > half_peak:
            left = mid
        else:
            right = mid
    return left + right


def indistinguishability_bound(max_ratio, reflection, minimum_efficiency_ratio):
    no_int = reflection**2 + (1 - reflection)**2
    visibility_max = 2 * reflection * (1 - reflection) / no_int
    return (1 - max_ratio / minimum_efficiency_ratio) / visibility_max


def evaluate():
    # H. Qiao et al., Science 380, 1030 (2023), Figs 1, 3, 4;
    # Qiao, UChicago PhD, ch. 3 Figs 3.16, 3.20, 3.21 and Eq. 3.22.
    reflection, far, far_width = .61, .139, .003
    measured_min, min_width = .0125, .0018
    time_ns = np.arange(-1600., 1600., .125)
    no_int = reflection**2 + (1 - reflection)**2
    cross = 2 * reflection * (1 - reflection)
    matches = [overlap_squared(time_ns, 8.4, 8.3, delay_ns=dt) for dt in (0., 150.)]
    phonon = [no_int - cross * match for match in matches]
    q_ratio = phonon[0] / no_int
    predicted_click = [x * q_ratio for x in (far - far_width, far, far + far_width)]
    width = fwhm(time_ns, 16., 16.7)
    assert abs(width - fwhm(time_ns[::2], 16., 16.7)) < 1e-8

    # Independent analytic Fourier transform for a pair of equal-width sech pulses.
    test_sigma, test_freq = 16.35, 4.7
    y = 2 * math.pi**2 * test_sigma * test_freq * 1e-3
    assert abs(overlap_squared(time_ns, test_sigma, test_sigma, test_freq)
               - (y / math.sinh(y))**2) < 1e-12

    assert measured_min - min_width < predicted_click[1] < measured_min + min_width
    ratio_max = (measured_min + min_width) / (far - far_width)
    # R uncertainties and efficiency drift below are explicit sensitivity assumptions.
    min_contrast = indistinguishability_bound(ratio_max, .605, .95)
    assert 0 < min_contrast < 1
    return {
        "source_doi": "10.1126/science.adg8715",
        "R_single_phonon": reflection, "HOM_calibration_far_click": [far, far_width],
        "two_phonon_observed_zero_click": [measured_min, min_width],
        "time_overlap_sq_at_zero_150ns": matches, "P11_zero_150ns": phonon,
        "P11_infinite_delay": no_int, "predicted_zero_to_far": q_ratio,
        "predicted_zero_click_using_far_interval": predicted_click,
        "predicted_visibility": 1 - q_ratio, "reported_visibility": [.910, .013],
        "frequency_width_sigmas_ns": [16., 16.7], "predicted_FWHM_MHz": width,
        "reported_FWHM_MHz": 9.5, "reported_minus_predicted_MHz": 9.5 - width,
        "conditional_full_tag_overlap_lower": min_contrast,
        "conditional_pure_path_tag_trace_distance_upper": math.sqrt(1 - min_contrast**2),
        "fully_tagged_eff_ratio_needed_at_center": measured_min / far,
    }


def close(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, (float, int)):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10)
    return a == b


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--check", action="store_true")
    flags.add_argument("--write", action="store_true")
    args = parser.parse_args()
    target = Path(__file__).resolve().with_name("independent_results.json")
    result = evaluate()
    if args.write:
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        assert close(result, json.loads(target.read_text(encoding="utf-8")))
    print("3050 independent OK")
