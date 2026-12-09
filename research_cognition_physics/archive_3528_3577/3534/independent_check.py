"""Bare Re-187 storage-ring audit. Run with --check to compare the saved table."""
import argparse
import json
import math
from pathlib import Path


def threshold(neutral_q, electronic_difference, binding, level, parent_mass):
    continuum = neutral_q - electronic_difference
    available = continuum + binding - level
    recoil = available ** 2 / (2 * parent_mass)
    return {
        "continuum_ground_Q_keV": continuum,
        "K_Q_keV": available,
        "two_body_antineutrino_keV": available - recoil,
        "recoil_eV": 1000 * recoil,
    }


def surviving(ions, half_life_years, gamma, beam_half_hours, hours):
    lab_rate = math.log(2) / (half_life_years * 365.25 * 86400 * gamma)
    elapsed = hours * 3600
    common_survival = 2 ** (-hours / beam_half_hours)
    converted = -math.expm1(-lab_rate * elapsed)
    return {
        "daughter_to_parent": math.expm1(lab_rate * elapsed),
        "daughters_without_beam_loss": ions * converted,
        "daughters_equal_beam_losses": ions * common_survival * converted,
    }


def calculated():
    ion_mass_keV = 187 * 931494.10242
    binding = 72.97 - (2.663 - 15.31)
    point_dirac = 510.99895 * (1 - math.sqrt(1 - (76 / 137.035999) ** 2))
    thresholds = {
        label: {str(level): threshold(q, 15.31, binding, level, ion_mass_keV)
                for level in (0.0, 9.75)}
        for label, q in [("1996_inputs", 2.663), ("replace_neutral_Q_only", 2.4709)]
    }
    ratio = 42.3e9 / 32.9
    result = {
        "inputs": {"source": "10.1103/PhysRevLett.77.5190",
                   "updated_neutral_Q_source": "10.1103/PhysRevLett.127.072502",
                   "proper_half_life_years": [32.9, 2.0],
                   "beam_loss_half_life_hours": 4.5, "gamma": [1.373, .002],
                   "rates_in_1e-10_per_second_stat_sys": {
                       "Schottky": [6.29, .19, .40], "position": [7.05, .28, .34]}},
        "conditional_K_binding_keV": binding,
        "point_Dirac_K_binding_keV": point_dirac,
        "thresholds": thresholds,
        "historical_neutral_to_bare_half_life_ratio": ratio,
        "ratio_box_each_input_one_width": [
            (42.3 - 1.3) * 1e9 / (32.9 + 2.0), (42.3 + 1.3) * 1e9 / (32.9 - 2.0)],
        "proper_rate_per_second_from_half_life": math.log(2) / (32.9 * 365.25 * 86400),
        "half_life_years_separate_rate_centers": {
            name: math.log(2) / (rate * 1e-10 * 365.25 * 86400)
            for name, rate in [("Schottky", 6.29), ("position", 7.05)]},
        "one_amplitude_rescale_at_fixed_phase_space_from_14_year_estimate":
            math.sqrt(14 / 32.9),
        "illustrative_beam_counts_N0_1e8": {
            str(hours): surviving(1e8, 32.9, 1.373, 4.5, hours)
            for hours in (1.8, 4.7, 5.0)},
    }
    assert thresholds["1996_inputs"]["9.75"]["K_Q_keV"] > 60
    assert thresholds["replace_neutral_Q_only"]["0.0"]["continuum_ground_Q_keV"] < 0
    assert abs(point_dirac - binding) < 2
    assert result["ratio_box_each_input_one_width"][0] > 1e9
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    # The last digits are below all quoted precision and can vary with libm.
    encoded = json.dumps(calculated(), indent=2, sort_keys=True)
    table = json.loads(encoded, parse_float=lambda x: float(f"{float(x):.12g}"))
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != table:
            raise SystemExit("3534 independent results mismatch")
        print("3534 independent OK")
    else:
        path.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8")
