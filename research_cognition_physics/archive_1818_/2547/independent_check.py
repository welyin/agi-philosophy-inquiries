"""Two-photon angular readout using only the two published mode populations."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


OUTPUT = Path(__file__).with_name("independent_results.json")


def sinc(angle):
    return math.sin(angle) / angle if angle else 1.0


def angular_counts(relative_intensity, coherence, center, halfwidth):
    return (1 + relative_intensity * (1 + math.cos(6 * center) * sinc(6 * halfwidth)) / 2
            + 2 * math.sqrt(relative_intensity) * coherence * math.cos(3 * center) * sinc(3 * halfwidth))


def three_bins(relative_intensity, coherence, halfwidth):
    origin, midpoint, far = [angular_counts(relative_intensity, coherence, x, halfwidth)
                             for x in (0, math.pi / 6, math.pi / 3)]
    return (origin + far - 2 * midpoint) / (2 * midpoint)


def integral(rate, duration):
    return (1 - cmath.exp(-rate * duration)) / rate if rate else duration


def calculate():
    orbital_sq_ratio = math.factorial(6)**2 / (math.factorial(3) * math.factorial(9))
    factor = 2 * orbital_sq_ratio
    angle = math.radians(5)
    ideal_weight = 1 / (1 + factor)
    pop = [1.0, 1.5, 2.0]
    predictions = {}
    for width in (0., angle):
        prediction = [three_bins(factor * ratio, 0.36, width) for ratio in pop]
        for ratio, value in zip(pop, prediction):
            x = factor * ratio
            assert abs(value - x * sinc(6 * width) / (1 + x * (1 - sinc(6 * width)) / 2)) < 2e-14
            for coherence in (-1., 0., 1.):
                assert abs(value - three_bins(x, coherence, width)) < 2e-14
        predictions[str(round(math.degrees(width)))] = [round(p, 10) for p in prediction]
    midpoint_widths = [(i + 0.5) * 2 * angle / 2000 - angle for i in range(2000)]
    for center in (0, math.pi / 3):
        sample = sum((1 - math.cos(3 * (center + w)))**2 for w in midpoint_widths) / len(midpoint_widths)
        assert abs(sample - angular_counts(1, -1, center, angle)) < 1e-7
    decay_a, decay_b, mismatch, duration = 2., 1., 0.7, 1.
    contrast = 2 * integral((decay_a + decay_b)/2 + 1j*mismatch, duration).real / (
        integral(decay_a, duration) + integral(decay_b, duration)).real
    return {"relative_local_intensity_per_population_ratio": round(factor, 10),
            "ideal_probability_39": round(ideal_weight, 10),
            "source_pair_population_ratio_and_standard_error": [1.5, 0.5],
            "phase_blind_three_bin_predictions_lower_central_upper_by_halfwidth_degrees": predictions,
            "balanced_dark_over_bright_at_five_degrees": round(
                angular_counts(1, -1, 0, angle) / angular_counts(1, 1, 0, angle), 12),
            "example_dimensionless_pair_decay_rates_mismatch_gate": [decay_a, decay_b, mismatch, duration],
            "example_unresolved_time_contrast": round(contrast, 10)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    serialized = json.dumps(calculate(), indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if args.check:
        if OUTPUT.read_text(encoding="utf-8") != serialized:
            raise SystemExit("stored results differ")
    else:
        OUTPUT.write_bytes(serialized.encode("utf-8"))
    print(hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:12])
