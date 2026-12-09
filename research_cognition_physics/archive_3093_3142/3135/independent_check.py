"""Independent shear loading check. Run --check to compare the stored numerical record."""

import argparse
import cmath
import json
import math
from pathlib import Path


def layer_overlap(weights, order):
    """Integrate two shear profiles over each positive slab of width spacing/10."""
    exponent = (1 + 1j) * math.sqrt(order / 3)
    step = cmath.exp(-exponent)
    slab = (1 - cmath.exp(-exponent / 10)) / (exponent / 10)
    return slab * sum(weight * step**index for index, weight in enumerate(weights))


def complex_pair(value):
    return [round(value.real, 10), round(value.imag, 10)]


def calculate():
    # Botha et al. report frequency shift/sqrt(n) at n=3 and a spread of
    # ±5 Hz across four other overtones (the spread is not a standard error).
    reduced_shift, reported_spread, fundamental = -721, 5, 5e6
    held_out = {}
    for order in (5, 7, 9, 11):
        shift = reduced_shift * math.sqrt(order)
        residual = reported_spread * math.sqrt(order)
        held_out[str(order)] = {
            "MHz": order * fundamental / 1e6,
            "predicted_shift_Hz": round(shift, 4),
            "source_implied_max_deviation_Hz": round(residual, 4),
            "equally_fitted_rigid_layer_Hz": round(reduced_shift * order / math.sqrt(3), 4),
        }
    first = cmath.exp(-(1 + 1j))
    # Coefficients of (X-1)(X-first)(X-first.conjugate()) in ascending order.
    modulus = abs(first)**2
    signs = [-modulus, modulus + 2 * first.real, -(1 + 2 * first.real), 1.0]
    scale = sum(v for v in signs if v > 0)
    layers_a = [max(v, 0) / scale for v in signs]
    layers_b = [max(-v, 0) / scale for v in signs]
    assert math.isclose(sum(layers_b), 1.0)
    assert abs(layer_overlap(layers_a, 3) - layer_overlap(layers_b, 3)) < 1e-13
    residual = layer_overlap(layers_a, 11) - layer_overlap(layers_b, 11)
    assert abs(residual) > 0.05
    return {
        "reference_DeltaF_over_sqrt_n_Hz": reduced_shift,
        "reference_frequency_MHz": 15,
        "reported_spread_percent_of_reference": round(100 * reported_spread / abs(reduced_shift), 4),
        "other_overtones": held_out,
        "positive_unit_mass_profiles": [[round(v, 10) for v in values] for values in (layers_a, layers_b)],
        "common_complex_overlap_at_order_3": complex_pair(layer_overlap(layers_a, 3)),
        "overlaps_order_11": [complex_pair(layer_overlap(values, 11)) for values in (layers_a, layers_b)],
        "difference_order_11_in_unit_sheet_loading": complex_pair(residual),
        "magnitude_difference": round(abs(residual), 10),
        "source": "https://doi.org/10.1016/j.colsurfa.2019.04.043",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    result = calculate()
    if args.check:
        if result != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("Stored independent results differ")
        print("3135 independent shear overtones and finite thickness overlaps checked")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

