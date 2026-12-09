"""Ru inertial and spectroscopic ports.  All time outputs use picoseconds."""
import argparse
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def interval(reading):
    mean, width = reading
    return mean - width, mean + width


def ratio_box(a, b):
    return [a[0] / b[1], a[1] / b[0]]


def run(d):
    cfg = d["conditional_certification"]
    mass_unit = d["keV_per_u_c2"]
    masses = [mass_unit * m for m in cfg["bare_ground_mass_u_envelope"]]
    gamma_spectrum = d["ru_spectrum_kev"]
    spectral_box = interval(gamma_spectrum)
    epsilon_e = cfg["total_transition_spectral_environment_difference_max_kev"]
    energy_box = [spectral_box[0] - epsilon_e, spectral_box[1] + epsilon_e]
    almass = d["al_direct_26m_over_26_ground_mass_split_kev_over_c2"]
    alphoton = d["al_gamma_level_kev"]
    al_ratio = almass[0] / alphoton[0]
    al_box = ratio_box(interval(almass), interval(alphoton))
    massgap = d["reported_mass_split_kev_over_c2"]
    ru_ratio = massgap[0] / gamma_spectrum[0]
    transferred = [al_box[i] * energy_box[i] for i in range(2)]
    q = d["ring_charge_in_e"]
    p0 = q * d["central_rigidity_Tm"] * d["momentum_GeV_over_c_per_Tm_per_e"] * 1e6
    m0 = sum(masses) / 2
    t0 = d["period_ns_ground"][0] * 1000
    t_upper = cfg["upper_period_ns"] * 1000
    g0 = math.hypot(1, p0 / m0)
    gt = d["transition_gamma_nominal"]
    # The mean value bounds also cover the virtual mass-only step at fixed p.
    full_mass = [masses[0], masses[1] + max(energy_box[1], transferred[1], interval(massgap)[1])]
    da = cfg["initial_momentum_half_acceptance_relative_to_central"]
    outer = cfg["outer_momentum_half_acceptance_for_derivative"]
    raw_p = [p0 * (1 - da), p0 * (1 + da)]
    ext_p = [p0 * (1 - outer), p0 * (1 + outer)]
    g_lo = math.hypot(1, ext_p[0] / full_mass[1])
    g_hi = math.hypot(1, ext_p[1] / full_mass[0])
    eta = max(abs(1 / gt_local**2 - 1 / g**2)
              for gt_local, g in itertools.product(cfg["transition_gamma_over_accepted_orbits"],
                                                    [g_lo, g_hi]))
    beta_lo = math.sqrt(1 - 1 / g_lo**2)
    recoil_rel = energy_box[1] / masses[0] * (1 + 1 / beta_lo)
    # Boost the outgoing four-momentum, then bound the change of its spatial norm.
    assert raw_p[0] * (1 - recoil_rel) >= ext_p[0]
    assert raw_p[1] * (1 + recoil_rel) <= ext_p[1]
    recoil_dlogp = -math.log1p(-recoil_rel)
    populations_dlogp = math.log1p(da) - math.log1p(-da)
    # |T2-T1| <= max(T1,T2) |ln(T2/T1)|; exact for a finite pair as an inequality.
    max_recoil_step = t_upper * eta * recoil_dlogp
    max_population_step = t_upper * eta * populations_dlogp
    observed = d["reported_period_split_ps"]
    floor = observed[0] - cfg["observed_split_widths_for_discrimination"] * observed[1]
    bias = cfg["net_uncancelled_two_endpoint_timing_bias_ps"]
    optical_central = t0 / g0**2 * al_ratio * gamma_spectrum[0] / m0
    mass_log = [math.log1p(transferred[0] / masses[1]) / g_hi**2,
                math.log1p(transferred[1] / masses[0]) / g_lo**2]
    # For an event anchored at its independently observed ground period.
    rlo, rhi = [v * 1000 for v in interval(d["period_ns_ground"])]
    forecast = [rlo * math.expm1(mass_log[0] - eta * recoil_dlogp) - bias,
                rhi * math.expm1(mass_log[1] + eta * recoil_dlogp) + bias]
    assert forecast[0] < observed[0] < forecast[1]
    assert max_population_step + bias < floor and max_recoil_step + bias < floor
    return {
        "nondecay_peak_center_difference_before_rounding_ps":
            (d["period_ns_isomer"][0] - d["period_ns_ground"][0]) * 1000,
        "ru_inertia_over_gap_at_printed_centers": ru_ratio,
        "ru_inertia_over_gap_one_printed_width_box_no_environment": ratio_box(interval(massgap), spectral_box),
        "ru_inertia_over_gap_box_with_conditioned_environment": ratio_box(interval(massgap), energy_box),
        "al_inertia_over_gap": al_ratio,
        "al_inertia_over_gap_one_width_box": al_box,
        "ru_mass_predicted_by_al_kev_over_c2": al_ratio * gamma_spectrum[0],
        "ru_mass_predicted_by_al_one_width_plus_environment_box": transferred,
        "ru_measured_minus_transferred_mass_center_kev_over_c2": massgap[0] - al_ratio * gamma_spectrum[0],
        "ru_kinematics": {
            "reference_momentum_GeV_over_c": p0 / 1e6,
            "central_gamma_from_rigidity_and_rounded_mass": g0,
            "central_slip": 1 / gt**2 - 1 / g0**2,
            "certified_gamma_interval_conditional": [g_lo, g_hi],
            "conditional_max_abs_slip": eta,
            "conditional_max_emission_momentum_over_initial": recoil_rel,
            "conditional_max_pure_kick_timing_ps_before_extra_bias": max_recoil_step,
            "conditional_max_distinct_populations_timing_ps_if_equal_mass_before_bias": max_population_step,
            "conditional_slip_needed_for_equal_mass_event_to_reach_three_width_benchmark":
                (floor - bias) / (t_upper * recoil_dlogp),
            "conditional_zero_mass_event_upper_with_bias_ps": max_recoil_step + bias,
            "conditional_zero_mass_populations_upper_with_bias_ps": max_population_step + bias,
            "three_width_population_landmark_ps_not_per_event_measurement": floor,
            "leading_period_split_predicted_by_al_and_ru_gamma_ps": optical_central,
            "conditional_tracked_event_window_ps_at_registered_ground_period": forecast,
            "photon_cascade_nuclear_recoil_upper_bound_kev": energy_box[1]**2 / (2 * masses[0])
        }
    }


def close(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(close(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    declared = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    result = run(declared)
    saved = HERE / "results.json"
    if args.write:
        saved.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        assert close(result, json.loads(saved.read_text(encoding="utf-8"))), "3046 results mismatch"
        print("3046: independent spectra, calibrated ring and finite recoil bounds verified")
