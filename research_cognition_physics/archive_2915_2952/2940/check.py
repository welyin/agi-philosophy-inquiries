"""Recompute round 2940 from printed source inputs, without digitizing figures."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent


def interval(mean, width, nwidth=1):
    return [mean - nwidth * width, mean + nwidth * width]


def compare_zero_temperature(data):
    eos = data["thermodynamic"]
    bragg = data["early_bragg"]
    conversion = 6 * math.pi / 5
    predicted = conversion * eos["zeta"]
    width = conversion * eos["zeta_width"]
    # The transformation r/R=sin(t) resolves the density's fractional power.
    nodes, weights = np.polynomial.legendre.leggauss(48)
    t = (nodes + 1) * math.pi / 4
    area = (math.pi / 4) * weights * np.sin(t) ** 2
    shape = float((area @ np.cos(t) ** 5) / (area @ np.cos(t) ** 4))
    analytic = 256 / (105 * math.pi)
    assert abs(shape - analytic) < 1e-13
    trap_factor = analytic / bragg["xi_for_LDA"] ** 0.25
    result = {
        "contact_from_energy_slope": predicted,
        "quoted_width_from_slope": width,
        "energy_slope": -3 * eos["zeta"] / 5,
        "lda_shape_factor": shape,
        "trap_to_uniform_divisor": trap_factor,
        "reconstructed_uniform_from_printed_rounded_trap_zero": bragg["trap_zero_estimate"] / trap_factor,
    }
    for label, scale in [("published", 1), ("estimated_field_shift", 1 + bragg["estimated_upward_fraction"])]:
        observed = scale * bragg["uniform_zero_estimate"]
        obs_width = scale * bragg["uniform_zero_width"]
        gap = predicted - observed
        result[label] = {
            "uniform_bragg": observed,
            "contact_residual_EOS_minus_Bragg": gap,
            "z_if_independent_Gaussian_widths_and_fixed_scale": gap / math.hypot(width, obs_width),
            "signed_box_gap_for_1_and_2_widths": [gap - k * (width + obs_width) for k in [1, 2]],
            "zeta_implied_by_Bragg": observed / conversion,
            "energy_slope_implied_by_Bragg": -observed / (2 * math.pi),
        }
    return result


def compare_spectra(data):
    rf, bragg, budget = data["rf"], data["focused_bragg"], data["budget"]
    coefficient = 16 * math.sqrt(2) / (45 * math.pi ** 2)
    u = bragg["u"]
    a_inf = coefficient * rf["contact"] / u
    c_as_fitted = bragg["fit"] * u / coefficient
    ans = {
        "OPE_coefficient": coefficient,
        "predicted_asymptotic_amplitude": a_inf,
        "finite_fit_divided_by_RF_asymptote": bragg["fit"] / a_inf,
        "apparent_contact_if_finite_window_is_asymptotic": c_as_fitted,
        "same_Bragg_static_contact_from_row": bragg["from_same_static_moments"] * u / coefficient,
        "nearby_rows_apparent_contacts": [a * k / coefficient for _, k, a, _, _ in bragg["neighbor_rows"]],
    }
    for k in [1, 2]:
        c_lo, c_hi = interval(rf["contact"], rf["width"], k)
        u_lo, u_hi = interval(u, budget["u_assumed_width"], k)
        a_lo, a_hi = interval(bragg["fit"], bragg["fit_width"], k)
        shift_limit = c_lo - a_hi * u_hi / coefficient
        ans[f"{k}_quoted_width_box"] = {
            "RF_asymptotic_interval_with_u_budget": [coefficient * c_lo / u_hi, coefficient * c_hi / u_lo],
            "finite_amplitude_interval": [a_lo, a_hi],
            "largest_apparent_finite_contact": a_hi * u_hi / coefficient,
            "minimum_total_contact_shift_to_reconcile": shift_limit,
            "shift_as_fraction_of_lower_RF": shift_limit / c_lo,
            "remaining_amplitude_gap_with_example_shift_budget":
                coefficient * (c_lo - budget["illustrative_total_contact_shift"]) / u_hi - a_hi,
        }
        assert shift_limit > budget["illustrative_total_contact_shift"]
    return ans


def pair_moments(y, beta_recoil):
    """Unit positive mass split between +/- y to enforce detailed balance."""
    backward = math.exp(-beta_recoil * y)
    p_plus = 1 / (1 + backward)
    p_minus = backward / (1 + backward)
    return np.array([p_plus + p_minus, y * (p_plus - p_minus), y * y])


def moment_witness(data):
    spec = data["moment_witness"]
    u, tau = data["focused_bragg"]["u"], data["focused_bragg"]["tau"]
    beta_recoil = u * u / tau
    mass = spec["mass_per_particle"]
    low, middle, first_high = spec["frequencies_over_recoil"]
    base = pair_moments(middle, beta_recoil)
    low_pair = pair_moments(low, beta_recoil)
    rows = []
    for high in [first_high] + spec["other_upper_locations"]:
        high_pair = pair_moments(high, beta_recoil)
        p = (base[1] - low_pair[1]) / (high_pair[1] - low_pair[1])
        change = mass * ((1 - p) * low_pair + p * high_pair - base)
        assert 0 < p < 1 and max(abs(change[0]), abs(change[1])) < 1e-13
        rows.append({"high": high, "high_fraction": p, "change_m0": change[0],
                     "change_m1": change[1], "change_m2": change[2],
                     "effective_high_k_energy_change_in_EF": 0.75 * u * u * change[2]})
    envelope = spec["model_remainder"]
    bound = 2 * envelope["absolute_envelope_amplitude"] / (3 * envelope["onset_y"] ** 1.5)
    return {"beta_recoil": beta_recoil, "rows": rows,
            "example_with_additional_envelope": {"m2_error_bound": bound,
                                                  "energy_over_EF_error_bound": 0.75 * u * u * bound}}


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return round(float(value), 11)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((BASE / "inputs.json").read_text(encoding="utf-8"))
    report = rounded({"zero_temperature": compare_zero_temperature(inputs),
                      "finite_temperature_spectra": compare_spectra(inputs),
                      "positive_spectrum_witness": moment_witness(inputs)})
    target = BASE / "results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == report, "Stored numeric results differ"
        print("2940 main checks passed")
    else:
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
