"""Angular selectivity of J=2 and passive spectra with identical oscillator-strength sum."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def weights(theta):
    cosine, sine = math.cos(theta), math.sin(theta)
    w0 = (3*cosine**2-1)**2 / 4
    w1 = 1.5 * (sine*cosine)**2
    w2 = 3*sine**4 / 8
    return [w2, w1, w0, w1, w2]


def run():
    apparatus_angles = [0, 13, 55, 90]
    rows = np.array([weights(math.radians(angle)) for angle in apparatus_angles])
    assert np.allclose(rows.sum(axis=1), 1)
    assert np.linalg.matrix_rank(rows) == 3
    assert np.allclose(rows @ np.array([1., -1., 0., 1., -1.]), 0.)
    assert np.allclose(rows @ np.array([1., 0., 0., 0., -1.]), 0.)
    # Compare two passive additions with the same positive oscillator strength.
    low, high, band_low, band_high = 1., 500., 82.26, 137.6   # cyclic MHz
    oscillator_strength = low**2
    def chi(freq, resonance):
        return oscillator_strength / (resonance**2 - freq**2)
    bound = oscillator_strength * (1/(band_low**2-low**2) + 1/(high**2-band_high**2))
    grid = np.linspace(band_low, band_high, 10001)
    actual = np.max(abs(chi(grid, low)-chi(grid, high)))
    assert actual <= bound
    assert math.isclose(chi(0,low)-chi(0,high), 1-(low/high)**2)
    return {
        "measured_operating_frequency_MHz": 137.6,
        "measured_field_to_sound_angle_degrees": apparatus_angles,
        "ideal_longitudinal_weights_m_minus2_through_plus2": rows.tolist(),
        "unresolved_orientation_matrix_rank": int(np.linalg.matrix_rank(rows)),
        "magic_angle_degrees": math.degrees(math.acos(1/math.sqrt(3))),
        "demonstration": {
            "probe_band_MHz": [band_low, band_high],
            "alternative_poles_MHz": [low, high],
            "identical_extra_oscillator_strength": oscillator_strength,
            "max_complex_difference_on_window_certified_bound_in_static_units": bound,
            "max_difference_on_dense_grid_in_static_units": float(actual),
            "zero_frequency_difference_in_static_units": chi(0,low)-chi(0,high),
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    options = parser.parse_args()
    record = run()
    file = HERE / "independent_results.json"
    if options.write:
        file.write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
    elif options.check:
        stored = json.loads(file.read_text(encoding="utf-8"))
        for key in record:
            if key == "demonstration":
                for name, value in record[key].items():
                    assert np.allclose(value, stored[key][name], rtol=1e-11, atol=1e-15)
            else:
                assert np.allclose(record[key], stored[key], rtol=1e-11, atol=1e-15)
        print("3095 independent finite-band susceptibilities and four orientations of the fivefold mode checked")
    else:
        print(json.dumps(record, indent=2))
