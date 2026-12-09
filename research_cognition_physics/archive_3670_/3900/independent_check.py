"""Electron-loss spectroscopy and a separately calibrated membrane calorimeter."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def calculate(data):
    thickness = data["film_thickness_nm_rounded"]
    current = data["exemplar_beam_current_nA_rounded"]
    energy = data["energy_per_inelastic_collision_eV"]
    de = data["spread_from_zero_loss_peak_removal_eV"]
    resistance = data["heat_resistance_K_per_nW"]
    dr = data["heat_resistance_reported_variation"]
    measured_rise = data["temperature_rise_K_rounded"]
    energies = []
    for path, dl in zip(data["mean_free_paths_nm"], data["mean_free_path_reported_variations_nm"]):
        expected_count = thickness / path
        energy_per_e = expected_count * energy
        nonzero = -math.expm1(-expected_count)
        # Explicitly include the zero-loss electrons in the incident denominator.
        count_weights = [math.exp(-expected_count) * expected_count**n / math.factorial(n)
                         for n in range(32)]
        inelastic_mean = sum(n * energy * weight for n, weight in enumerate(count_weights))
        assert math.isclose(sum(count_weights[1:]), nonzero, rel_tol=1e-14)
        assert math.isclose(inelastic_mean / sum(count_weights[1:]), energy_per_e / nonzero,
                            rel_tol=1e-14)
        energies.append({
            "mean_event_count": expected_count,
            "prob_nonzero_independent_collisions": nonzero,
            "predicted_eV_per_incident": energy_per_e,
            "predicted_eV_per_nonzero": energy_per_e / nonzero,
            "corner_sensitivity_eV_fixed_thickness": [
                thickness * (energy-de) / (path+dl),
                thickness * (energy+de) / (path-dl)],
        })
    high = energies[0]
    predicted_nW = high["predicted_eV_per_incident"] * current
    observed_nW = measured_rise / resistance
    detected_eV = observed_nW / current
    nominal_beam_nW = current * data["acceleration_kV"][0] * 1000
    E_lo, E_hi = high["corner_sensitivity_eV_fixed_thickness"]
    examples = data["same_mean_examples"]
    a, b = examples["heat_model_A_eV"], examples["heat_model_B_eV"]
    loss = examples["loss_per_electron_eV"]
    assert a != b and sum(a) == sum(b)
    assert all(0 <= q <= l for model in (a,b) for q,l in zip(model,loss))
    return {
        "spectroscopic_prediction_for_80_and_200_keV": energies,
        "thick_film_80_keV": {
            "incident_beam_power_mW": nominal_beam_nW / 1e6,
            "predicted_heat_nW_if_losses_thermalize": predicted_nW,
            "predicted_temperature_rise_K": predicted_nW * resistance,
            "spectral_and_resistance_corner_K_at_nominal_thickness_and_current": [
                E_lo * current * (resistance-dr), E_hi * current * (resistance+dr)],
            "observed_heat_nW_from_rounded_temperature": observed_nW,
            "observed_eV_per_incident_from_rounded_temperature": detected_eV,
            "heat_fraction_of_incident_energy": observed_nW / nominal_beam_nW,
            "ratio_rounded_heat_over_spectral_loss": observed_nW / predicted_nW,
            "temperature_residual_observed_minus_predicted_K": measured_rise - predicted_nW * resistance,
            "extra_mean_eV_per_incident_to_close": detected_eV - high["predicted_eV_per_incident"],
            "required_mean_eV_per_nonzero_at_same_zero_fraction": detected_eV / high["prob_nonzero_independent_collisions"],
        },
        "fixed_energy_predicted_200_over_80_heat_per_electron": (
            energies[1]["predicted_eV_per_incident"] / high["predicted_eV_per_incident"]),
        "model_endpoint_slope_for_conditional_loss_eV_per_nm": energy / (2 * data["mean_free_paths_nm"][0]),
        "example_equal_heat_per_incident_eV": sum(a) / len(a),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))
    result = calculate(data)
    path = HERE / "independent_results.json"
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("3900 independent: %.5f K" % result["thick_film_80_keV"]["predicted_temperature_rise_K"])


if __name__ == "__main__":
    main()
