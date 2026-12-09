"""Independent one-frequency identifiability test with a strictly stable spring."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def noise_power(phase, amp, variance, angle, beta):
    along = phase*math.cos(angle) + amp*math.sin(angle)
    across = -phase*math.sin(angle) + amp*math.cos(angle)
    return beta*(along**2 * variance + across**2 / variance) + (
        1-beta)*(phase**2 + amp**2)


def evaluate(design):
    frequency = design["frequency_Hz"]
    second = design["other_frequency_Hz"]
    scale = design["relative_change_in_compliance_at_first_f"]
    beta = design["in_band_single_mode_efficiency"]
    a = math.sqrt(design["count_PSD_X"] / beta)
    b = math.sqrt(design["count_PSD_Y"] / beta)
    sq = ((1-design["OPA_parameter"]) / (1+design["OPA_parameter"]))**2
    natural = frequency * math.sqrt(1 - 1/scale)
    stiffness = design["mirror_mass_kg"] * (2*math.pi*natural)**2
    ratio_g = 1 / scale
    shear = (1-scale)*b/a
    coef_after = scale*b + shear*a
    assert math.isclose(coef_after, b, abs_tol=1e-15)
    powers = []
    for angle in design["angles_rad"]:
        p = noise_power(a, b, sq, angle, beta)
        q = noise_power(a, coef_after, sq, angle, beta)
        assert math.isclose(p, q, rel_tol=1e-14)
        powers.append([angle,p,q])
    off = noise_power(a, b, 1, 0, beta)
    # Recover both input-axis sensitivities from the two noise differences.
    diag, cross = sq-1, 1/sq-1
    dp = noise_power(a, coef_after, sq, 0, beta)-off
    dq = noise_power(a, coef_after, sq, math.pi/2, beta)-off
    det = diag**2-cross**2
    x = (diag*dp-cross*dq)/det
    y = (diag*dq-cross*dp)/det
    assert math.isclose(x, design["count_PSD_X"], rel_tol=1e-13)
    assert math.isclose(y, design["count_PSD_Y"], rel_tol=1e-13)
    first_line = scale*ratio_g
    assert math.isclose(first_line, 1)
    other_compliance = 1/(1-(natural/second)**2)
    other_line = other_compliance * ratio_g
    eta, delta_eta = design["published_squeeze_injection_efficiency_and_error"]
    loss, delta_loss = design["published_cavity_fractional_loss_and_error"]
    finesse, length = design["published_nominal_arm_finesse_and_length_m"]
    pole = design["speed_of_light_m_per_s"]/(4*finesse*length)
    cavity = 1/(1+(frequency/pole)**2)
    assert math.isclose(beta, eta*(1-loss*cavity))
    beta_min = (eta-delta_eta) * (1-(loss+delta_loss)*cavity)
    beta_max = (eta+delta_eta) * (1-(loss-delta_loss)*cavity)
    return {
        "phase_gain_a_count_per_sqrtHz": a, "original_recoil_b_count_per_sqrtHz": b,
        "extra_spring_natural_Hz": natural, "extra_stiffness_per_mirror_N_per_m": stiffness,
        "optical_shear_coefficient": shear,
        "actual_mechanical_recoil_PSD_ratio": scale**2,
        "apparent_recoil_PSD_ratio_after_shear": (coef_after/b)**2,
        "off_PSD_counts2_per_Hz": off,
        "angle_total_PSD_for_models_A_B": powers,
        "identified_X_Y_from_model_B": [x, y],
        "same_frequency_rotor_line_ratio": first_line,
        "ratio_true_MG2_over_hbar_model_B_to_A": ratio_g**2,
        "ratio_naive_invariant_B_to_A": first_line**2*b/coef_after,
        "same_frequency_independent_known_force_ratio": scale,
        "maximum_two_equal_relative_error_bounds_to_separate_known_force_strict": (scale-1)/(scale+1),
        "other_frequency_compliance_ratio_single_fixed_spring": other_compliance,
        "other_frequency_rotor_line_ratio_single_fixed_spring": other_line,
        "two_equal_relative_error_bounds_to_separate_other_line_strict": (1-other_line)/(1+other_line),
        "beta_sensitivity_at_fixed_pole_rectangle": [beta_min,beta_max],
        "beta_relative_interval": [beta_min/beta,beta_max/beta]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    result = evaluate(inputs["design"])
    saved = HERE/"independent_results.json"
    if args.check:
        assert result == json.loads(saved.read_text(encoding="utf-8"))
        print("3878 shear, spring, detector and independent known-force checks passed")
    else:
        saved.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
