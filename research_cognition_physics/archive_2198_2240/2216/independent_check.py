"""Same-event conditional ion reordering, oriented current, and mechanical energy."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def populations(angle, direction_policy):
    # Entries are (initial D, initial A, Born weight) after the native D energy read.
    events = [(0, 1, math.cos(angle) ** 2 / 2),
              (0, 0, math.sin(angle) ** 2 / 2), (1, 0, .5)]
    spin = {}
    path = {-1: 0., 0: 0., 1: 0.}
    gain = cross = 0.
    for d, a, prob in events:
        df, af = (a, d) if d == 0 else (d, a)
        key = f"{d}{df}{af}"
        spin[key] = spin.get(key, 0.) + prob
        if d == 1:
            routes = [(0, 1.)]
        elif direction_policy == 0:
            routes = [(-1, .5), (1, .5)]
        else:
            routes = [(direction_policy * (2 * a - 1), 1.)]
        for orientation, weight in routes:
            path[orientation] += prob * weight
            gain += prob * weight * (df - d)
            cross += prob * weight * orientation * (df - d)
    return {"spin_rows_d_df_af": spin, "path_minus_idle_plus": list(path.values()),
            "role_gain_in_gaps": gain, "signed_path_times_gain": cross}


def ion_sidebands():
    # Kaufmann et al. 2017, pp. 2–3, measured COM frequencies / MHz, occupation increases.
    z, radial_low, radial_high = 1.488, 1.927, 3.248
    frequencies = [z, math.sqrt(3) * z,
                   radial_low, math.sqrt(radial_low**2 - z**2),
                   radial_high, math.sqrt(radial_high**2 - z**2)]
    populations = [.05, .013, .03, .04, .02, .01]
    widths = [.01, .006, .02, .02, .01, .01]
    total = sum(f * n for f, n in zip(frequencies, populations))
    radius = sum(f * w for f, w in zip(frequencies, widths))
    return {"six_frequencies_MHz": frequencies, "delta_population": populations,
            "printed_widths": widths, "total_delta_E_over_h_MHz": total,
            "simultaneous_one_printed_width_range_MHz": [total - radius, total + radius],
            "total_vibrational_increment_J": total * 1e6 * 6.62607015e-34}


def current_test():
    # Physical constants and an explicit independent orbit calibration (40 u approximation).
    elementary_charge, atomic_mass = 1.602176634e-19, 1.66053906660e-27
    mass = 40 * atomic_mass
    duration, axial_hz = 42e-6, 1.488e6
    h = 6.62607015e-34
    hbar = h / (2 * math.pi)
    separation = (2 * 8.9875517923e9 * elementary_charge**2 /
                  (mass * (2 * math.pi * axial_hz)**2)) ** (1 / 3)
    radius = separation / 2
    inertia = 2 * mass * radius**2
    mu0 = 4 * math.pi * 1e-7
    heights = [2 * radius, 3 * radius]
    pulses = [mu0 * elementary_charge * radius**2 /
              (2 * (radius**2 + z**2)**1.5) for z in heights]

    # Independent polygon integration for a nonuniform half turn. Reflection changes orientation.
    angles = math.pi * (0.5 - 0.5 * np.cos(np.linspace(0., math.pi, 1601)))
    def integrate(sign, z):
        pos = radius * np.column_stack([np.cos(angles), sign * np.sin(angles)])
        steps = np.diff(pos, axis=0)
        mid = (pos[1:] + pos[:-1]) / 2
        moments = mid[:, 0] * steps[:, 1] - mid[:, 1] * steps[:, 0]
        separation_squared = (mid**2).sum(axis=1) + z**2
        return (mu0 / (4 * math.pi)) * 2 * elementary_charge * sum(
            moments / separation_squared**1.5)
    for sign in [-1, 1]:
        for z, expected in zip(heights, pulses):
            assert abs(integrate(sign, z) / expected - sign) < 2e-6
    ratio_bounds = [((r*r + 4) / (r*r + 9))**1.5 for r in (.95, 1.05)]
    return {"reference_separation_m": separation, "reference_radius_m": radius,
            "conditional_signed_angular_momentum_time_integral_abs_kg_m2": math.pi * inertia,
            "time_mean_angular_momentum_abs_over_hbar": math.pi * inertia / (duration * hbar),
            "finite_time_minimum_average_rotation_energy_over_h_MHz":
                inertia * math.pi**2 / (2 * duration**2 * h * 1e6),
            "pulse_integrals_T_s_at_two_and_three_radii": pulses,
            "far_near_ratio": pulses[1] / pulses[0],
            "ratio_interval_if_five_percent_radius_range_monotone_rotation": ratio_bounds,
            "signed_energy_joint_far_T_s_in_gap_units": pulses[1] / 4}


def canonical(value):
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical(v) for v in value]
    if isinstance(value, float):
        return float(format(value, ".10g"))
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    cases = [populations(math.pi / 4, p) for p in [-1, 0, 1]]
    assert np.allclose([c["signed_path_times_gain"] for c in cases], [-.25, 0., .25])
    for case in cases:
        np.testing.assert_allclose(case["path_minus_idle_plus"], [.25, .50, .25])
        np.testing.assert_allclose(list(case["spin_rows_d_df_af"].values()), [.25, .25, .5])
    rows = {"theta_pi_over_4_route_minus_random_plus": cases,
            "native_routing_sweep": [populations(t, 0)["role_gain_in_gaps"]
                                     for t in (0, math.pi/4, math.pi/2)],
            "bounds_two_sided_95_Hoeffding_3500_unconditioned_shots":
                math.sqrt(2 * math.log(40)/3500),
            "sideband_energy_2017": ion_sidebands(), "future_current_test": current_test()}
    result = json.dumps(canonical(rows), sort_keys=True, indent=2) + "\n"
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        if target.read_text(encoding="utf-8") != result:
            raise ValueError("Independent result changed")
    else:
        target.write_text(result, encoding="utf-8")
    print("2216 independent", hashlib.sha256(result.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
