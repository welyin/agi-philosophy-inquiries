"""Round 2362: transcribed optical-switch calibration and causal/readback tests."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def calc(p):
    gate, source = p["weak_native_gate_source_means"]
    central, lower, upper = p["weak_uncorrected_g2_central_minus_plus"]
    product = central * gate * source
    # A binary witness is sufficient for existence. Actual photon numbers need not be binary.
    joint = np.array([[1 - gate - source + product, source - product],
                      [gate - product, product]])
    assert np.all(joint >= 0) and np.isclose(joint.sum(), 1)
    g_source_given_gate = joint[:, 1] / joint.sum(axis=1)
    # Independently sampled original bit O, only its later readback depends on the source.
    occupancy = p["illustrative_start_occupancy"]
    survival = joint[1] / joint.sum(axis=0) / occupancy
    assert np.all((survival >= 0) & (survival <= 1))
    source_marginal = np.array([1 - source, source])
    readback = occupancy * survival
    backward_law = np.array([(1 - readback) * source_marginal,
                             readback * source_marginal])
    forward_law = np.column_stack((1 - g_source_given_gate, g_source_given_gate))
    forward_law *= np.array([1 - gate, gate])[:, None]
    assert np.allclose(backward_law, joint) and np.allclose(forward_law, joint)
    # Gate dephasing leaves all number-diagonal readouts unchanged.
    bell = np.array([1., 0., 0., 1.]) / math.sqrt(2)
    dephased = np.diag(bell**2)
    fidelity = float(bell @ dephased @ bell)
    assert np.isclose(fidelity, 0.5)
    rate = 1000. / p["s1_window_us"]
    clock_a = p["s_rate_model_constant"]
    slope = p["s_rate_model_kcount_inverse"]
    count = np.array(p["s1_source_counts"])
    external = np.array(p["s1_empty_cavity_external_photons"])
    factor = clock_a - slope * rate * count
    de = p["s_table_source_path_eff"][0]
    linear = count / de
    rate_corrected = count / (de * factor)
    inferred_low_rate = count / (factor * external)
    # Anchor the optical path only at the low count setting; solve for future detector counts.
    a_eff = inferred_low_rate[0]
    predicted_counts = a_eff * external * clock_a / (1 + a_eff * external * slope * rate)
    assert np.isclose(predicted_counts[0], count[0])
    assert np.allclose(inferred_low_rate, de, atol=p["s_table_source_path_eff"][1])
    gain = p["fig4_gain_at_e_fold_outside"][0]
    write_read = p["fig4_no_source_write_read"][0] / math.e
    e_photon = p["SI_planck_J_s"] * p["SI_c_m_per_s"] / (p["s_table_source_nm"] * 1e-9)
    poisson = []
    for mean in [p["fig4a_stored_mean"], p["fig3_stored_mean"]]:
        none = math.exp(-mean)
        one = mean * none
        poisson.append({"mean": mean, "p_empty": none, "single_given_nonempty": one / (1 - none),
                        "max_mean_contrast_if_single_has_no_effect": 1 - none - one})
    def fmt(x):
        if isinstance(x, np.ndarray):
            return fmt(x.tolist())
        if isinstance(x, list):
            return [fmt(v) for v in x]
        if isinstance(x, dict):
            return {k: fmt(v) for k, v in x.items()}
        if isinstance(x, float):
            return float(format(x, ".12g"))
        return x
    return fmt({"round": p["round"], "weak_uncorrected_joint_moment": product,
        "weak_uncorrected_covariance": product - gate*source,
        "weak_gate_number_weighted_source": product / gate,
        "weak_gate_number_weighted_source_quoted_g2_endpoints_fixed_means":
            [source * (central - lower), source * (central + upper)],
        "matching_binary_law_rows_late_gate_cols_source": joint,
        "forward_model_source_prob_by_prior_gate_0_1": g_source_given_gate,
        "reverse_model_retention_given_prior_occupied_and_source_0_1": survival,
        "reverse_model_source_prob_by_prior_gate_0_1": [source, source],
        "dephased_dual_rail_Bell_fidelity_ideal_lossless": fidelity,
        "stored_coherent_pulse_mixtures": poisson,
        "strong_switch_peak_ratio": p["fig3_detected_source_mode_peaks"][0] /
                                    p["fig3_detected_source_mode_peaks"][1],
        "supplement_s1_naive_exterior_photons": linear,
        "supplement_s1_rate_corrected_exterior_photons_rounded_nominal": rate_corrected,
        "supplement_s1_inferred_low_rate_path_factor": inferred_low_rate,
        "supplement_s1_predict_registered_counts_from_row_A_and_given_exterior": predicted_counts,
        "max_background_counts_in_50us": p["max_background_kcounts_per_s"] / rate,
        "return_fraction_per_incident_gate_at_fitted_e_fold": write_read,
        "detected_return_per_10000_incident_gate_at_fitted_e_fold": 10000 * write_read *
                                                               p["s_table_gate_path_eff"][0],
        "gain_before_times_outcoupling": p["fig4_gain_at_e_fold_before_outcoupling"][0] *
                                         p["cavity_outcoupling_eff"],
        "J_per_852nm_source_photon": e_photon,
        "J_equivalent_source_transmission_difference_400": e_photon *
                                    p["fig4b_approx_switched_before_and_after_outcoupling"][1],
        "J_equivalent_source_transmission_difference_1p4": e_photon * gain})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(calc(json.loads((HERE / "inputs.json").read_text(encoding="utf8"))),
                          indent=2, allow_nan=False) + "\n").encode("utf8")
    dest = HERE / "results.json"
    if args.check:
        if dest.read_bytes() != payload:
            raise SystemExit("2362 result mismatch")
    else:
        with dest.open("xb") as handle:
            handle.write(payload)
    print("2362", hashlib.sha256(payload).hexdigest()[:12])
