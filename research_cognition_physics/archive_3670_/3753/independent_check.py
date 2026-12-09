"""Hanford reflected-power momentum budget and a separate photon counting design."""
import argparse
import json
import math
from pathlib import Path


BASE = Path(__file__).resolve().parent


def reflection_bounds(loss, cos_angle):
    ratio = loss / (1 - loss)
    return {
        "max_fractional_loss": loss,
        "absorptive_excess_percent": 50 * ratio,
        "all_elastic_and_absorptive_excess_interval_percent": [
            50 * (1 - 1 / cos_angle) * ratio,
            50 * (1 + 1 / cos_angle) * ratio,
        ],
    }


def compound_moments(absorb, fano):
    # One trial is a shot; divide covariances by the mean incident count.
    mean = 2 - absorb
    var_j = 4 - 3 * absorb + (fano - 1) * mean**2
    var_q = absorb + (fano - 1) * absorb**2
    cov = absorb + (fano - 1) * mean * absorb
    corr = cov / math.sqrt(var_j * var_q)
    return {"var_J_over_n_pz2": var_j, "var_Q_over_n_E2": var_q,
            "cov_JQ_over_n_pz_E": cov, "corr": corr}


def compute(d):
    c = d["c_m_s"]
    u = math.cos(math.radians(d["incidence_deg"]))
    energy = d["h_Js"] * c / (d["lambda_nm"] * 1e-9)
    pz = energy * u / c
    ref_power = d["gravity_force_pN"] * 1e-12 * c / (2*u)
    measured, width = d["mean_R"]
    count = d["number_of_spots"]
    budgets = {}
    for z in (1, 2, 3):
        mean_loss = 1 - (measured - z*width)
        assert 0 <= count * mean_loss < 1
        budgets[str(z)] = {
            name: reflection_bounds(count * weight * mean_loss, u)
            for name, weight in (("four_spot_equal", 1/count), ("two_y_equal", 0.5),
                                 ("one_spot_or_unknown_nonnegative_weights", 1.0))
        }
    response = []
    scattering_factor = (1 + 1/u) / 2
    for excess in d["approx_fractional_excess_range"]:
        absorption = 2 * excess / (1 + 2 * excess)
        min_nonspec = excess / (scattering_factor + excess)
        weighted_z = {
            name: (measured - 1 + min_nonspec / factor) / width
            for name, factor in (("Y_equal", count/2), ("one_spot", count))
        }
        response.append({"target_fractional_force_excess": excess,
                         "necessary_absorbed_fraction_if_only_absorption": absorption,
                         "necessary_heat_modulation_uW_at_selected_force": 2*excess*ref_power*1e6,
                         "min_missing_fraction_arbitrary_elastic_scatter": min_nonspec,
                         "O3_error_units_needed_for_scatter_if_stable": weighted_z})
    absorbed = budgets["2"]["four_spot_equal"]["max_fractional_loss"]
    eta = d["example_phase_overlap"]
    shot = {str(f): compound_moments(absorbed, f) for f in (0, 1, d["example_noise_fano"])}
    assert math.isclose(shot["0"]["corr"], -1, abs_tol=1e-10)
    assert shot["1"]["cov_JQ_over_n_pz_E"] > 0
    return {
        "reflection_uncertainty_sensitivity": budgets,
        "angle_cos": u, "photon_energy_J": energy, "one_absorbed_normal_impulse_Ns": pz,
        "design_reflected_modulation_power_mW": 1000*ref_power,
        "required_properties": response,
        "reported_path_loss_percent_range": [100*(1-v) for v in reversed(d["path_throughput_range"])],
        "single_photon_design": {
            "absorbed_fraction_for_example": absorbed,
            "conditional_Bell_fidelities_identity_marker_complete_dephasing": [1, (1+eta)/2, 0.5],
            "per_launch_Xcorrelations_identity_marker_complete_dephasing": [
                1-absorbed, (1-absorbed)*eta, 0
            ],
            "reflected_or_absorbed_count_moments": shot,
        }
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute(json.loads((BASE / "independent_inputs.json").read_text(encoding="utf-8-sig")))
    if args.check:
        assert result == json.loads((BASE / "independent_results.json").read_text(encoding="utf-8-sig"))
        print("3753 independent checks passed")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
