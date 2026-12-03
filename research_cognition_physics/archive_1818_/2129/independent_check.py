"""Use Michigan relative-pair motion to predict the Bernien four-photon line."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
H = 6.62607015e-34
M85 = 84.9117897379 * 1.66053906892e-27


def kinetic_c6(radius_um, relative_speed, length_factor=1.0):
    radius = length_factor * radius_um * 1e-6
    speed = length_factor * relative_speed
    return M85 * speed**2 * radius**6 / 4


def peak_mhz(c6, radius_um):
    return c6 / (2 * H * (radius_um * 1e-6)**6 * 1e6)


def radius_um(c6, line_mhz):
    return (c6 / (2 * H * line_mhz * 1e6))**(1/6) * 1e6


def numbers(values):
    return [round(x, 9) for x in values]


def run():
    radius, speed, coarse_separation, measured_peak = 8.78, .182, 5.7, 12.2
    c6 = kinetic_c6(radius, speed)
    theory = 5.77e-58
    prediction = peak_mhz(c6, coarse_separation)
    data_box = [kinetic_c6(r, v, m) for r, v, m in itertools.product(
        (radius-.02, radius+.02), (speed-.008, speed+.008), (.98, 1.02))]
    low, high = min(data_box), max(data_box)
    # Design specification only. The two printed Harvard central readings do
    # not supply these hard, jointly guaranteed error budgets.
    radius_box = (5.7 * .97, 5.7 * 1.03)
    line_box = (measured_peak-.1, measured_peak+.1)
    ratio = [2 * H * (r * 1e-6)**6 * f * 1e6 / amplitude
             for r, f, amplitude in itertools.product(radius_box, line_box, (low, high))]
    candidate = {}
    for k in (.5, 1., 2.):
        candidates = [radius_um(k * c, f) for c, f in itertools.product((low, high), line_box)]
        candidate[str(k)] = numbers([min(candidates), max(candidates)])
    assert .5 < min(ratio) < 1 < max(ratio) < 2
    assert abs(kinetic_c6(radius, speed, 1.02) / c6 - 1.02**8) < 1e-12
    assert abs(peak_mhz(c6, radius_um(c6, measured_peak)) - measured_peak) < 1e-12
    echo_radii = [(theory / (H * f * 1e6))**(1/6) * 1e6 for f in (4, 8)]
    projected_depth = math.sqrt(2**(1/3)-1)
    assert abs((1+projected_depth**2)**(-3) - .5) < 1e-12
    return {
        "motion_85Rb": {
            "radius_um_and_fit": [8.78, .02], "relative_m_per_s_and_fit": [.182, .008],
            "common_physical_length_multiplier_box": [.98, 1.02],
            "kinetic_pair_shift_at_birth_MHz": round(M85 * speed**2 / (4*H*1e6), 9),
            "C6_times_1e58_kinetic_electronic": numbers([c6*1e58, theory*1e58]),
            "kinetic_C6_corner_box_times_1e58": numbers([low*1e58, high*1e58]),
            "fractional_C6_rss_as_in_motion_paper": round(math.hypot(
                8*.02, 6*.02/radius, 2*.008/speed), 9),
        },
        "independent_87Rb_traps_70S": {
            "coarse_independently_measured_separation_um": coarse_separation,
            "four_photon_line_MHz_motion_electronic_measured": numbers(
                [prediction, peak_mhz(theory, coarse_separation), measured_peak]),
            "C6_87_over_C6_85_motion_at_printed_centres": round(measured_peak/prediction, 9),
            "implied_radius_um_using_85Rb_motion": round(radius_um(c6, measured_peak), 9),
            "geometry_partly_refined_by_spectroscopy_not_input_um": 5.74,
        },
        "proposed_joint_hard_budget_not_experimental_errors": {
            "distance_um": numbers(radius_box), "peak_MHz": numbers(line_box),
            "C6_87_over_C6_85_identification_interval": numbers([min(ratio),max(ratio)]),
            "required_radius_um_by_ratio": candidate,
        },
        "same_isotope_rotary_echo": {
            "data_images_kept_per_setting": [10000,5000], "pulse_ns": 250,
            "two_channel_candidate_3D_radii_at_4MHz_um": numbers(echo_radii),
            "electronic_pair_shift_at_nominal_10um_MHz": round(2*peak_mhz(theory,10), 9),
            "depth_over_measured_radius_for_factor_two_projection_shift": round(projected_depth, 9),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = (json.dumps(run(), indent=2) + "\n").encode("utf8")
    path = HERE / "independent_results.json"
    if parser.parse_args().check:
        if path.read_bytes() != result:
            raise ValueError("independent spectroscopy check differs from its receipt")
    else:
        path.write_bytes(result)
    print(hashlib.sha256(result).hexdigest()[:12])
