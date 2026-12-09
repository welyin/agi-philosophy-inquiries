"""Cross-arm test of spatially weighted mirror compliance at fixed radiation force."""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


def h2_transfer(a, b, h2_read_radius, offset_response):
    spot = .002
    effective_h1 = math.hypot(.045, spot)
    effective_h2 = math.hypot(h2_read_radius, spot)
    central_fraction = (b / a) * 1691**2 * effective_h1 / effective_h2
    if offset_response:
        q = (.08 / effective_h2)**2
        kernel_ratio = math.exp(-q) * float(np.i0(q))
    else:
        kernel_ratio = 0.
    return (1 - central_fraction * kernel_ratio) / (1 - central_fraction)


def calculate():
    a, da = 5.58e-10, .04e-10
    b, db = 4.8e-17, .2e-17
    h1_original_check = 1 / (1 - b * 2091**2 / a)
    # The 3.4 and 3.5 cm figures come from two publications, not a statistical interval.
    scans = {}
    for mode in (False, True):
        values = [h2_transfer(amp, deform, width, mode)
                  for amp, deform, width in itertools.product(
                      [a-da, a+da], [b-db, b+db], [.034, .035])]
        scans["half_space" if mode else "negligible_offset"] = {
            "central_nominal": h2_transfer(a, b, .035, mode),
            "conditional_envelope": [min(values), max(values)]}
    r, thick = .125, .1
    inertia_by_mass = r*r/4 + thick*thick/12
    spot_centroid_max = .005 + .02 * .08
    angle_fraction = .010 * spot_centroid_max / inertia_by_mass
    gain_to_displacement = 3000.
    c, m, theta = 299792458., 42.3, math.radians(18.5)
    gains = [2.98e-22, 2.94e-22]
    compliances = [gain * gain_to_displacement * c / (2 * math.cos(theta)) for gain in gains]
    notches = [1 / (2*math.pi*math.sqrt(m * value)) for value in compliances]
    return {
        "H1_2091_Hz_calibration_ratio_within_training_set": h1_original_check,
        "H1_to_H2_at_1691_Hz": scans,
        "H2_reported_approx_ratio": 1.45,
        "far_spot_effective_to_central_half_space": float(np.i0((.08/math.hypot(.035,.002))**2)
            * math.exp(-(.08/math.hypot(.035,.002))**2)),
        "centered_probe_gaussian_power_outside_aperture_H1": math.exp(-2*(r/.045)**2),
        "off_center_force_gaussian_outside_aperture_log10_upper": -2*((r-.08)/.002)**2/math.log(10),
        "example_centroid_error_m": spot_centroid_max,
        "example_ratio_of_rotation_to_translation": angle_fraction,
        "Virgo_WE_NE_h_per_W": gains,
        "Virgo_WE_NE_effective_m_per_N": compliances, "Virgo_derived_notch_Hz": notches,
        "Virgo_one_width_min_extra_difference_h_per_W": (2.97-2.95)*1e-22,
        "Virgo_equal_gain_min_extra_each_relative": (2.97-2.95)/(2.97+2.95),
    }


def agree(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(agree(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(agree(a, b) for a,b in zip(x, y))
    return math.isclose(x, y, rel_tol=1e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--check", action="store_true")
    flags.add_argument("--write", action="store_true")
    args = parser.parse_args()
    target = Path(__file__).resolve().with_name("independent_results.json")
    result = calculate()
    if args.write:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    else:
        assert agree(result, json.loads(target.read_text(encoding="utf8")))
    print("3051 independent OK")
