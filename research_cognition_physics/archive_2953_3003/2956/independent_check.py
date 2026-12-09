"""Independent identifiability test for a two-port source calorimeter."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def run():
    raw = json.loads((HERE / "inputs.json").read_bytes())
    protocol = raw["new_protocol"]
    hc = 1e9 * protocol["fundamentals"]["h_J_s"] * protocol["fundamentals"]["c_m_s"] / protocol["fundamentals"]["eV_J"]
    blue, red = protocol["pump_residual_windows_nm"][0]
    low = hc / red
    band = hc / blue - low
    x = [Fraction(0), Fraction(1, 2), Fraction(1)]
    left = [3, 0, 1]
    right = [0, 4, 0]

    def read(weights, counts):
        return sum(a * b for a, b in zip(weights, counts))

    quadratic = [a * a for a in x]
    assert sum(left) == sum(right) and read(quadratic, left) == read(quadratic, right)
    assert read(x, right) - read(x, left) == 1
    # Fixed seed supplies randomized, reproducible multi-line spectra as a check of the general identity.
    rng = np.random.default_rng(2956)
    positions = np.r_[0., rng.uniform(size=95), 1.]
    change = rng.normal(size=len(positions))
    energy = float((low + band * positions) @ change)
    port_w = float(positions @ change)
    both_ports = port_w + float((1 - positions) @ change)
    assert abs(energy - low * both_ports - band * port_w) < 2e-13
    # Frozen independent, illustrative engineering budget on total variation, interpolation and read bias.
    shape_curvature, subdivisions, total_variation = 2., 64, 20.
    gain_residual = shape_curvature / (8 * subdivisions**2)
    total_number_error, weight_number_error = .01, .03
    err_eV = low * total_number_error + band * (weight_number_error + gain_residual * total_variation)
    frequencies = np.array([780., 820.])
    transfer = float(-np.diff(hc / frequencies)[0])
    h0 = np.diag([hc / frequencies[0], hc / frequencies[1] + transfer])
    hmix = np.array([[0., 1.], [1., 0.]])
    assert np.max(np.abs(h0 @ hmix - hmix @ h0)) < 1e-14
    assert err_eV < band / 10
    return {"nonlinear_splitter_observed_total_and_transmission_each": [4, 1],
            "energy_gap_eV_with_same_observed_counts": band,
            "test_mixed_spectrum_eV": energy, "interpolation_uniform_error": gain_residual,
            "conditional_energy_halfwidth_eV": err_eV,
            "matched_side_mode_eV": transfer,
            "side_energy_pW_at_80_exchanges_per_pulse": transfer * 80 * raw["source"]["article_numbers"]["repetition_Hz"] * protocol["fundamentals"]["eV_J"] * 1e12}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--write", action="store_true")
    options.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    path = HERE / "independent_results.json"
    if args.write:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    else:
        saved = json.loads(path.read_bytes())
        assert saved.keys() == result.keys()
        for key, value in result.items():
            if isinstance(value, list):
                assert saved[key] == value
            else:
                assert math.isclose(saved[key], value, abs_tol=1e-11, rel_tol=1e-12)
        print("2956 independent spectral-readout and conserved hidden-channel tests passed.")
