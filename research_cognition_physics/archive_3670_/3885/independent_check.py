"""TiB2 heat-only identities, branch counts, and a proposed joint energy check."""

import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def wilson(successes, size):
    z = 1.959963984540054
    p = successes / size
    den = 1 + z * z / size
    center = (p + z * z / (2 * size)) / den
    half = z / den * math.sqrt(p * (1 - p) / size + z * z / (4 * size**2))
    return [center - half, center + half]


def compute(inputs):
    data = inputs["published_thesis_ch5"]
    report = inputs["heat_paper_rounded"]
    n1, n0 = data["excited_counts"], data["ground_counts"]
    size = n1 + n0
    ci = wilson(n0, size)
    assert ci[0] < data["approximate_ground_fraction_article"] < ci[1]
    assert ci[0] > data["ground_fraction_thesis_prose"]

    e = report["photon_rest_frame_energy_keV"]
    g0 = report["initial_kinetic_keV"] / report["lithium_rest_energy_keV"]
    beta_sq = g0 * (2 + g0) / (1 + g0)**2
    rate = inputs["external_mean_life_fs"] / report["velocity_attenuation_time_fs"]
    # Moments of beta(t) for beta(t)=beta0*exp(-t/D); E[(1-beta^2)^-1/2 -1].
    mean_g = 0.0
    mean_u2 = 0.0
    for n in range(1, 10):
        moment = beta_sq**n / (1 + 2 * n * rate)
        mean_g += math.comb(2 * n, n) * moment / 4**n
        mean_u2 += moment
    # gamma^2-1=u^2, so Var(gamma)=E[u^2]-2 E[g]-E[g]^2.
    var_g = mean_u2 - 2 * mean_g - mean_g**2
    intrinsic_var = e**2 * (mean_u2 / 3 + var_g)
    displacement_eV = 1000 * e * mean_g
    bounds = [3000 * intrinsic_var / (e * (2 + 4 * g0)), 1500 * intrinsic_var / e]
    assert bounds[0] <= displacement_eV <= bounds[1]
    instrument_sigma = report["ground_fwhm_keV"] / math.sqrt(8 * math.log(2))
    heat_var = intrinsic_var + instrument_sigma**2
    photon_error = inputs["photon_energy_readout_design_sigma_keV"]
    photon_var = intrinsic_var + photon_error**2
    same_sum_var = instrument_sigma**2 + photon_error**2
    shuffled_sum_var = heat_var + photon_var
    assert math.isclose(shuffled_sum_var - same_sum_var, 2 * intrinsic_var)
    # Independent location measurements at known sample sizes, absent drift.
    centroid_se = math.sqrt(heat_var / n1 + instrument_sigma**2 / n0)
    return {
        "heat_data": {"events": size, "ground_fraction": n0 / size,
                      "ground_fraction_wilson95": ci},
        "kinematics": {"upper_centroid_shift_eV_any_slowing": 1000 * e * g0,
                       "predicted_photon_centroid_shift_eV": displacement_eV,
                       "photon_intrinsic_sigma_keV": math.sqrt(intrinsic_var),
                       "mean_shift_bound_from_this_intrinsic_variance_eV": bounds,
                       "heat_shift_from_stopped_emitter_eV": -displacement_eV},
        "hypothetical_joint_readout": {
            "true_heat_photon_covariance_keV2": -intrinsic_var,
            "independent_pair_covariance_keV2": 0,
            "correct_pair_energy_sum_sigma_keV": math.sqrt(same_sum_var),
            "random_pair_energy_sum_sigma_keV": math.sqrt(shuffled_sum_var),
            "correlation_with_calibrated_independent_readout_noise":
                -intrinsic_var / math.sqrt(heat_var * photon_var)},
        "statistics_at_thesis_event_numbers": {
            "model_excited_centroid_standard_error_eV": 1000 * math.sqrt(heat_var / n1),
            "model_peak_separation_standard_error_eV": 1000 * centroid_se,
            "common_gain_relative_change_equal_to_predicted_shift":
                displacement_eV / (1000 * e)}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((ROOT / "independent_inputs.json").read_text(encoding="utf8"))
    output = compute(data)
    target = ROOT / "independent_results.json"
    if args.check:
        def same_tree(a, b):
            if isinstance(a, dict):
                return a.keys() == b.keys() and all(same_tree(a[k], b[k]) for k in a)
            if isinstance(a, list):
                return len(a) == len(b) and all(same_tree(x, y) for x, y in zip(a, b))
            return math.isclose(a, b, rel_tol=2e-12, abs_tol=2e-13)
        assert same_tree(output, json.loads(target.read_text(encoding="utf8")))
        print("3885 independent check OK")
    else:
        target.write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")
