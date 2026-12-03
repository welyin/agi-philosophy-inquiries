"""Bound excitation-band separation using only the eight-site open graph and frequency caps."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def exchange_rows(n):
    """Off-diagonal entries of I+2 sum P_s after the bipartite sign change."""
    rows = []
    for bits in range(1 << n):
        neighbours = []
        for edge in range(n - 1):
            mask = 3 << edge
            pair = (bits & mask) >> edge
            if pair in (1, 2):
                neighbours.append(bits ^ mask)
        rows.append(neighbours)
    return rows


def power_step(rows, values):
    return [(1 + len(row)) * values[i] + sum(values[j] for j in row)
            for i, row in enumerate(rows)]


def enclose_width(n, iterations, denominator):
    rows = exchange_rows(n)
    v = [1] * (1 << n)
    for _ in range(iterations):
        v = power_step(rows, v)
    av = power_step(rows, v)
    ratios = [Fraction(y, x) for x, y in zip(v, av)]
    central = [ratio for state, ratio in enumerate(ratios) if state.bit_count() == n // 2]
    lower = (min(central) - 1) / 2
    upper = (max(ratios) - 1) / 2
    lower_grid = (lower * denominator).__floor__()
    upper_grid = (upper * denominator).__ceil__()
    assert upper_grid - lower_grid <= 2
    # Check the independent floating spectrum, but the enclosure uses exact integers.
    matrix = np.diag([1.0 + len(row) for row in rows])
    for i, row in enumerate(rows):
        matrix[i, row] = 1.0
    width = (np.linalg.eigvalsh(matrix)[-1] - 1) / 2
    assert lower_grid / denominator <= width <= upper_grid / denominator
    return lower_grid, upper_grid


def number(x):
    return round(float(x), 9)


def calculate():
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    device, cfg = data["device"], data["calculation"]
    n = len(device["chain_sites_in_order"])
    grid = cfg["bound_denominator"]
    lo, hi = enclose_width(n, cfg["iterations"], grid)
    width_upper = Fraction(hi, grid)
    field_scale = Fraction(device["field_tesla"]) * Fraction(cfg["bohr_magneton_MHz_per_tesla"])
    low_g, high_g = map(Fraction, device["reported_effective_g_range"])
    low, high = low_g * field_scale, high_g * field_scale
    bare_gap = 2 * low - high
    # Floor at 1e-6 MHz when publishing numerical lower bounds.
    floor_six = lambda x: float((x * 1_000_000).__floor__()) / 1_000_000
    gaps = {cap: floor_six(bare_gap - Fraction(cap) * width_upper)
            for cap in cfg["illustrative_assembled_caps_MHz"]}
    return {
        "round": 2335,
        "exact_width_certificate_numerators": [lo, hi],
        "exact_width_certificate_denominator": grid,
        "nominal_off_site_frequency_range_MHz": [number(low), number(high)],
        "nominal_uncoupled_gap_MHz": number(bare_gap),
        "lower_gap_MHz_if_same_site_fields_and_each_assembled_bond_below_cap": gaps,
        "sufficient_positive_gap_cap_MHz_rounded_down": floor_six(bare_gap / width_upper),
        "comparison_pair12_approx_delta_g": number(Fraction(device["pair12_extra_line_approx_MHz"]) / field_scale),
        "nominal_FFT_spacing_MHz": number(1 / Fraction(device["single_site_observation_us"])),
        "nyquist_MHz": number(500 / Fraction(device["single_site_sampling_ns"])),
        "unadjusted_eight_spin_transition_fit_RMSE_from_text": None,
        "four_spin_two_route_numeric_residual_from_text_MHz": None,
        "new_raw_measurement_values_used": 0
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(calculate(), indent=2, allow_nan=False) + "\n").encode("utf-8")
    out = HERE / "results.json"
    if args.check:
        if payload != out.read_bytes():
            raise SystemExit("2335 replay mismatch")
    else:
        with out.open("xb") as file:
            file.write(payload)
    print("2335", hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
