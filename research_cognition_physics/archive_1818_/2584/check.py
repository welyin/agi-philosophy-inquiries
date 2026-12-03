"""Recompute the finite sideband inverse and predictions from the reported settings."""

import argparse
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def outputs(h, b, x):
    return h - 1j * x * b, b - 1j * x * h


def source_interval(i0, im, x):
    denominator = (1 + x*x) * (im + i0)
    return [(math.sqrt(im) + sign*x*math.sqrt(i0))**2 / denominator
            for sign in (-1, 1)]


def evaluate_example(source, x, orders):
    h, b = (complex(*parts) for parts in source)
    a0, am = outputs(h, b, x)
    i0, im = abs(a0)**2, abs(am)**2
    sum_i = i0 + im
    quadrature = 2 * (a0.conjugate()*am).imag / sum_i
    inferred_b = (im + x*x*i0 + x*sum_i*quadrature) / (1 + x*x)**2
    assert abs(inferred_b - abs(b)**2) < 1e-12
    strengths = [im*x**(2*(-1-m)) if m < 0 else i0*x**(2*m)
                 for m in orders]
    return {
        "source_B_fraction": abs(b)**2 / (abs(h)**2 + abs(b)**2),
        "order_intensities_common_units": strengths,
        "B_fraction_range_from_intensities": source_interval(i0, im, x),
        "relative_quadrature": quadrature,
        "balanced_analyzer_plus_port_conditional_probability": (1+quadrature)/2,
        "squared_B_from_quadrature": inferred_b
    }


def normalized(value):
    if isinstance(value, dict):
        return {k: normalized(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalized(v) for v in value]
    if isinstance(value, float):
        rounded = round(value, 12)
        return 0.0 if rounded == 0 else rounded
    return value


def calculate():
    data = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    paper, test = data["paper"], data["proposed_test"]
    wavelengths, powers = paper["probe_nm"], paper["coupled_probe_mW"]
    per_pulse = {}
    rates = {}
    for lam, power in zip(wavelengths, powers):
        photons_per_second = power * 1e-3 * lam * 1e-9 / (6.62607015e-34*299792458)
        rates[lam] = photons_per_second
        per_pulse[lam] = photons_per_second / (paper["repetition_MHz"]*1e6)
    x = test["X"]
    examples = [evaluate_example(test[k], x, test["orders"])
                for k in ("h0_b0_re_im", "h1_b1_re_im")]
    identical = max(abs(a-b) for a, b in zip(
        examples[0]["order_intensities_common_units"],
        examples[1]["order_intensities_common_units"]))
    assert identical < 1e-12
    n = test["conditional_registered_photons"]
    q = examples[0]["balanced_analyzer_plus_port_conditional_probability"]
    incorrect = sum(math.comb(n, k)*q**k*(1-q)**(n-k) for k in range(n//2+1, n+1))
    for phase_index in range(361):
        phase = phase_index * math.pi/180
        am = x * complex(math.cos(phase), math.sin(phase))
        b = (am + 1j*x) / (1+x*x)
        lower, upper = examples[0]["B_fraction_range_from_intensities"]
        assert lower-1e-12 <= abs(b)**2 <= upper+1e-12
    return normalized({
        "round": 2584,
        "derived_from_reported_input_settings": {
            "input_probe_photons_per_pulse_narrowband_at_carrier": per_pulse,
            "source_B_over_H_double_ratios_if_D3": {
                f"{num}_over_{den}": rates[num]/rates[den]
                for num, den in test["comparison_nm"]
            }
        },
        "normalized_fixed_wavelength_B_over_H_if_D3": test["fixed_wavelength_relative_power"],
        "unmeasured_examples": examples,
        "largest_example_intensity_difference": identical,
        "ideal_conditional_majority_error_independent_photons": incorrect,
        "order_2_over_order_0_if_noise_free": x**4
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    output = (json.dumps(calculate(), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    target = ROOT / "results.json"
    if arguments.check:
        if not target.exists() or target.read_bytes() != output:
            raise SystemExit("stored results differ")
    else:
        target.write_bytes(output)
    print(hashlib.sha256(output).hexdigest()[:12])
