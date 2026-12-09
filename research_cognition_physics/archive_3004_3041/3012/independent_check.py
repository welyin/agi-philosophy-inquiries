"""Independent first-order pressure checks for ammonium sulfate and the open Fe host."""
import argparse
import itertools
import json
from pathlib import Path


OUT = Path(__file__).with_name("independent_results.json")


def box(center, width):
    return [center - width, center + width]


def extremal(function, *intervals):
    values = [function(*items) for items in itertools.product(*intervals)]
    return [min(values), max(values)]


def separation(interval1, interval2):
    return max(0.0, interval1[0] - interval2[1], interval2[0] - interval1[1])


def calculate():
    # Lloveras et al. 2015, first-order part, high T minus low T.
    # Volume input is in 10^-6 m^3/kg; the result in K/GPa.
    delta_v = box(-2.9, .2)
    delta_s = box(65., 4.)
    total_s = box(130., 6.)
    slope = lambda v, s: 1000 * v / s
    hydro = extremal(slope, delta_v, delta_s)
    bad_hydro = extremal(slope, delta_v, total_s)
    cooling = box(-45., 4.)
    heating = box(-57., 4.)
    # Jerzak EPR. Convert the published K/kbar to K/GPa. Only b and c
    # enter calibration. The unsigned magnitude on a is enough to test it.
    b = box(0., 2.)
    c = box(53., 2.)
    a_magnitude = box(95., 2.)
    inferred_a = extremal(lambda h, y, z: h - y - z, hydro, b, c)
    assert inferred_a[1] < 0
    predicted_a_magnitude = [-inferred_a[1], -inferred_a[0]]
    isotropic_a_magnitude = [-hydro[1] / 3, -hydro[0] / 3]
    assert separation(predicted_a_magnitude, a_magnitude) == 0.
    assert separation(isotropic_a_magnitude, a_magnitude) > 75.
    assert separation(cooling, hydro) == 0. < separation(heating, hydro)
    assert separation(cooling, bad_hydro) > 15.
    # Independent closure in terms of specific potential energy.
    # These station endpoints are the published air diffraction brackets,
    # not equilibrium slopes extracted from temperature scans.
    low_p = [5.83, 8.79]
    high_p = [11.76, 15.74]
    dry_slope = .22
    secant = extremal(lambda p, q: 10. / (q - p), low_p, high_p)
    largest_dry_shift = dry_slope * (max(high_p) - min(low_p))
    return {
        "sulfate_slope_units": "K/GPa",
        "hydrostatic_central": slope(-2.9, 65.),
        "hydrostatic_interval": hydro,
        "cooling_observed": cooling,
        "heating_observed": heating,
        "heating_interval_gap": separation(heating, hydro),
        "incorrect_volume_jump_over_total_entropy": bad_hydro,
        "incorrect_choice_gap_to_cooling": separation(cooling, bad_hydro),
        "independent_single_crystal_b_c_intervals": [b, c],
        "third_axis_a_prediction_signed": slope(-2.9, 65.) - 53.,
        "third_axis_a_prediction_signed_interval": inferred_a,
        "third_axis_unsigned_EPR_interval": a_magnitude,
        "third_axis_unsigned_prediction": predicted_a_magnitude,
        "isotropic_assignment_unsigned_prediction": isotropic_a_magnitude,
        "gap_between_isotropic_prediction_and_observation":
            separation(isotropic_a_magnitude, a_magnitude),
        "Fe_air_two_isotherms_secant_K_per_MPa": secant,
        "Fe_two_isotherms_excess_temp_over_dry_prediction_K": 10. - largest_dry_shift,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = calculate()
    if args.write:
        OUT.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    elif data != json.loads(OUT.read_text(encoding="utf-8")):
        raise SystemExit("3012 independent result mismatch")
    print("3012 independent crystal, axis holdout and Fe source checks passed")
