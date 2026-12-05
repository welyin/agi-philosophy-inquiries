"""Optimize one public bit for a calibrated displaced physical aperture."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def relative_binary(p, q):
    return p * math.log(p/q) + (1-p) * math.log((1-p)/(1-q))


def logit(p):
    return math.log(p/(1-p))


def evaluate():
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    n = data["cells"]
    k = np.arange(n+1)
    width = data["thermal_position_width_over_shift"]
    panels = np.array([[0.5 * math.erfc((cut - value)/(math.sqrt(2) * width)) for value in k]
                       for cut in data["thresholds_in_shifts"]])
    steps = np.diff(panels, axis=1)
    weights = np.linalg.solve(steps.T, np.ones(n))
    slope = 1 / np.abs(weights).sum()
    probabilities = slope * np.abs(weights)
    reports = np.where(weights[:, None] < 0, 1 - panels, panels)
    response = probabilities @ reports
    offset = response[0]
    np.testing.assert_allclose(response, offset + slope*k, atol=1e-14)
    np.testing.assert_allclose(probabilities.sum(), 1, atol=1e-14)
    # Maximum-contrast certificate for the signed threshold mixture.
    dual = np.linalg.solve(steps, np.sign(weights))
    np.testing.assert_allclose(dual.sum(), np.abs(weights).sum(), atol=1e-12)
    assert np.max(np.abs(steps @ dual)) <= 1 + 1e-13
    w, v = data["thermal_bright_fractions"]
    bit_w, bit_v = float(offset + n*slope*w), float(offset + n*slope*v)
    modular_span = n * abs(logit(w) - logit(v) - slope*(logit(bit_w) - logit(bit_v)))
    assert modular_span > 0
    # A coherent test state with an unresolved reference. Off-diagonal terms do
    # not contribute to this position instrument, including after restriction.
    rng = np.random.default_rng(2491)
    amplitudes = rng.normal(size=2**n) + 1j*rng.normal(size=2**n)
    history_prob = np.abs(amplitudes)**2 / np.vdot(amplitudes, amplitudes).real
    occupations = np.array([h.bit_count() for h in range(2**n)])
    yes = history_prob @ response[occupations]
    predicted = (yes-offset)/slope
    assert abs(predicted - history_prob @ occupations) < 1e-13
    # Two nonthermal populations sharing one unrandomized geometric readout.
    f = panels[0]
    fraction = (f[2]-f[1]) / (f[2]-f[0])
    np.testing.assert_allclose(fraction*f[0]+(1-fraction)*f[2], f[1])
    epsilon = data["absolute_mean_count_accuracy"]
    trials = math.ceil(math.log(2/data["confidence_failure"]) / (slope*epsilon)**2)
    def rounded(x):
        return np.round(x, 10).tolist()
    return {"threshold_weights_before_normalization": rounded(weights),
            "setting_probabilities": rounded(probabilities), "slope": round(slope, 10),
            "offset": round(offset, 10), "conditional_yes": rounded(response),
            "smallest_singular_value": round(float(np.linalg.svd(steps, compute_uv=False)[-1]), 10),
            "single_setting_indistinguishable_means": [1, round(float(2*(1-fraction)),10)],
            "two_reference_click_probabilities": rounded([bit_w, bit_v]),
            "relative_entropy_original_nat": round(n*relative_binary(w,v),10),
            "relative_entropy_binary_nat": round(relative_binary(bit_w,bit_v),10),
            "all_state_modular_substitution_error_nat": round(modular_span,10),
            "held_out_random_state_mean": round(float(predicted),10),
            "starts_per_group_for_mean_difference_without_calibration_error": trials}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = json.dumps(evaluate(), indent=2) + "\n"
    path = HERE / "results.json"
    if args.check:
        if path.read_text(encoding="utf-8") != result:
            raise ValueError("Aperture checks differ")
    else:
        path.write_text(result, encoding="utf-8")
    print("2491", hashlib.sha256(result.encode()).hexdigest()[:12])
