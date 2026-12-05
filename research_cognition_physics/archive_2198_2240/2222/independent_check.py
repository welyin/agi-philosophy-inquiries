"""Compare a ground/space isotope force reading with a transport of the same isotopes."""

import argparse
import hashlib
import json
import math
from pathlib import Path


RESULT = Path(__file__).with_name("independent_results.json")


def box(centre, half):
    return centre - half, centre + half


def run():
    k_eff = 16105796.82
    pulse_time = 0.050128
    g_css = 8.72
    scale = k_eff * g_css * pulse_time**2
    fringe = (1.72 + 1.36) / 2  # rad/mm
    offset_mm = -0.175
    image_phase = fringe * offset_mm * -0.034
    image_width = abs(fringe * offset_mm * 0.011)

    orbit = box(-2.7e-7, 4.7e-7)
    ground_settings = [(1.5, 3.2), (-0.6, 3.7), (-2.5, 4.1), (-2.7, 3.6)]
    ground_boxes = [box(c * 1e-10, w * 1e-10) for c, w in ground_settings]
    ground = ground_boxes[0]  # Conditional transfer of the low/low pair
    envelope = (min(x[0] for x in ground_boxes), max(x[1] for x in ground_boxes))
    difference = (orbit[0] - envelope[1], orbit[1] - envelope[0])
    length = 400000  # Nominal design length, not orbit reconstruction
    ground_g = 9.80
    endpoint_average = [length / 2 * (ground_g * lo + g_css * hi)
                        for lo, hi in zip(ground, orbit)]
    curvature = 1.0e-17  # (m s^-2) m^-2; illustrative independent cap
    extra = curvature * length**3 / 12

    # A conserved neutron-count potential, constant on both experimental paths.
    amu = 1.66053906892e-27
    planck = 6.62607015e-34
    m85, m87 = 84.9117897379 * amu, 86.9091805310 * amu
    counts = (48, 50)
    chi = planck * 1.0  # h times one Hz, per neutron
    spec_jump = (counts[0] / m85 - counts[1] / m87) * chi
    lo, hi = 100000, 300000

    def step(h):
        z = min(1.0, max(0.0, (h - lo) / (hi - lo)))
        return z**3 * (10 - 15*z + 6*z**2)

    def profile(h):
        if h <= lo or h >= hi:
            return 0.0
        z = (h - lo) / (hi - lo)
        return 30 * z**2 * (1-z)**2 / (hi - lo)

    assert step(0) == 0 and step(length) == 1
    assert profile(0) == profile(length) == 0
    # Simpson integration checked independently against the analytic endpoint change.
    grids = 512
    dh = (hi - lo) / grids
    simpson = dh / 3 * sum((1 if j in (0, grids) else 4 if j % 2 else 2)
                           * profile(lo + j*dh) for j in range(grids + 1))
    assert abs(simpson - 1) < 1.0e-9
    assert abs(profile((lo+hi)/2) * (hi-lo) - 15/8) < 1.0e-13
    pair_hz = (counts[0] - counts[1]) * chi / planck
    delta_phase = -2 * math.pi * pair_hz * 0.125
    assert math.isclose(delta_phase, math.pi/2)
    return {
        "paper_table2_and_image_check": {
            "keff_g_T2_rad_per_eta": scale,
            "corrected_phase_and_width_from_published_eta_rad": [-2.7e-7*scale, 4.7e-7*scale],
            "rotated_xy_frame_phase_rad": image_phase,
            "from_rotation_width_alone_rad": image_width,
            "otherwise_three_settings_mean_from_most_negative_and_overall_rad":
                (4 * -0.117 + 0.556)/3,
            "minimum_spread_between_historical_settings_rad": (4 * -0.117 + 0.556)/3 + 0.556,
        },
        "paired_endpoints": {
            "ground_4_marginal_union_hull_eta": envelope,
            "orbit_accepted_force_eta_one_printed_width": orbit,
            "orbit_minus_ground_if_convex_mixture_eta": difference,
            "nominal_ground_to_orbit_affine_force_low_low_J_kg": endpoint_average,
            "nominal_curvature_allowance_J_kg": extra,
        },
        "conserved_charge_step_example": {
            "height_limits_m": [lo,hi], "per_neutron_energy_over_h_Hz": chi/planck,
            "difference_specific_work_85_minus_87_J_kg": spec_jump,
            "peak_added_down_acceleration_difference_m_s2": spec_jump*profile((lo+hi)/2),
            "local_capture_Q_changes_J": [0,0],
            "two_atom_swap_history_energy_difference_over_h_Hz": pair_hz,
            "extra_phase_after_one_eighth_s_rad": delta_phase,
            "ideal_quadrature_probabilities_without_then_with_step":
                [0.5,(1+math.sin(delta_phase))/2],
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run()
    rounded = json.loads(json.dumps(data), parse_float=lambda x: float(f"{float(x):.12g}"))
    contents = json.dumps(rounded, ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if json.loads(RESULT.read_text(encoding="utf-8")) != rounded:
            raise SystemExit("2222 independent results mismatch")
    else:
        RESULT.write_text(contents, encoding="utf-8")
    print("2222 independent", hashlib.sha256(contents.encode()).hexdigest()[:12])
