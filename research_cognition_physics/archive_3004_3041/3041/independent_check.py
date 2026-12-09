"""3041 independent iron thermometry and normalization audit (meV, kelvin)."""
import argparse
import json
import math
from pathlib import Path


OUTPUT = Path(__file__).with_name("independent_results.json")
KB = 0.08617333262


def ratio(energy, temperature):
    return math.exp(-energy / (KB * temperature))


def thermal_number(energy, temperature):
    return 1 / math.expm1(energy / (KB * temperature))


def halfwidth_comparison(first, second):
    a, da = first
    b, db = second
    overlap = [max(a - da, b - db), min(a + da, b + db)]
    return {
        "values_and_reported_widths": [first, second],
        "difference_first_minus_second": a - b,
        "minimum_common_multiplier_for_touch": abs(a - b) / (da + db),
        "overlap_at_one_width": overlap if overlap[0] <= overlap[1] else [],
    }


def paired_window(low, high, temperatures, energy_margin=0.0, contaminant=0.0):
    t_low, t_high = temperatures
    return [(1 - contaminant) * ratio(high + energy_margin, t_low),
            ratio(low - energy_margin, t_high) / (1 - contaminant)]


def calculated():
    thermal = halfwidth_comparison((1500, 100), (1450, 120))
    temperature_box = (1330, 1570)
    bands = {}
    for low, high in ((25, 35), (50, 60)):
        bands[f"{low}_{high}_meV"] = {
            "true_energy_response": paired_window(low, high, temperature_box),
            "conditional_2meV_margin_1pct_each_background":
                paired_window(low, high, temperature_box, 2, 0.01),
        }
    assert bands["50_60_meV"]["true_energy_response"][1] < bands["25_35_meV"]["true_energy_response"][0]
    first_energy, second_energy = 15, 65
    cold, target, hot = 300, 1450, 3500
    fraction = ((thermal_number(first_energy, target) - thermal_number(first_energy, cold))
                / (thermal_number(first_energy, hot) - thermal_number(first_energy, cold)))

    def mixed(energy):
        n = (1 - fraction) * thermal_number(energy, cold) + fraction * thermal_number(energy, hot)
        return n / (1 + n)

    assert abs(mixed(first_energy) - ratio(first_energy, target)) < 1e-13
    assert mixed(second_energy) > ratio(second_energy, target) + 0.012
    assert 0 < fraction < 1
    return {
        "temperature_comparison_K_NRI_minus_radiometry": thermal,
        "paired_sideband_windows_optical_prior_only": bands,
        "iron_relative_factors_NRI_minus_forward": halfwidth_comparison((0.871, 0.004), (0.866, 0.003)),
        "iron_absolute_factors_NRI_minus_forward": halfwidth_comparison((0.805, 0.003), (0.771, 0.017)),
        "forward_relative_at_298K_uses_9.7K_denominator": True,
        "NRI_f0_from_phonon_DOS": [0.9241, 0.0007],
        "two_temperature_linear_displacement_demo": {
            "temperatures_K_cold_target_hot": [cold, target, hot],
            "hot_fraction": fraction,
            "calibration_energy_meV": first_energy,
            "calibration_ratio_both": mixed(first_energy),
            "holdout_energy_meV": second_energy,
            "holdout_ratio_equilibrium": ratio(second_energy, target),
            "holdout_ratio_mixture": mixed(second_energy),
            "holdout_apparent_temperature_K": -second_energy / (KB * math.log(mixed(second_energy))),
        },
    }


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [rounded(item) for item in value]
    return round(value, 11) if isinstance(value, float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = rounded(calculated())
    if args.write:
        OUTPUT.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    elif results != json.loads(OUTPUT.read_text(encoding="utf8")):
        raise SystemExit("3041 independent results mismatch")
    else:
        print("3041 independent iron audit passed")
