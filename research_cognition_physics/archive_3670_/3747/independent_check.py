"""Thermal nuclear register and no-event electron preparation on separate Sb devices."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def relative_entropy_binary(p, q):
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def thermal_register(config, h, k, temperature):
    m = [j - 3.5 for j in range(8)]
    z = config["B_T"] * config["nuclear_abs_gamma_MHz_T"]
    q_abs = config["first_order_quadrupole_spacing_abs_MHz"]
    by_sign = []
    for q in [-q_abs, q_abs]:
        level_kelvin = [h / k * 1e6 * (-z * i + q * i**2 / 2) for i in m]
        weights = [math.exp(-(e - min(level_kelvin)) / temperature) for e in level_kelvin]
        total = sum(weights)
        p = [w / total for w in weights]
        purity = sum(w**2 for w in p)
        target = config["illustrative_required_target_population"]
        by_sign.append({
            "signed_q_MHz": q,
            "p_ground_plus_7half": p[-1],
            "p_highest_minus_7half": p[0],
            "p_top_code_m_5half_7half": sum(p[-2:]),
            "von_Neumann_entropy_bits": -sum(w * math.log2(w) for w in p),
            "purity": purity,
            "specified_ground_target_deltaF_min_J":
                k * temperature * relative_entropy_binary(target, p[-1]),
            "exact_ground_target_deltaF_over_h_GHz":
                -k * temperature * math.log(p[-1]) / h / 1e9
        })
    zeeman_K = h / k * 1e9 * config["B_T"] * config["electron_gamma_GHz_T"]
    boltzmann = math.exp(-zeeman_K / temperature)
    return {"T_K": temperature, "nuclear_zeeman_K": h / k * 1e6 * z,
            "leading_free_electron_zeeman_K": zeeman_K,
            "if_Gibbs_electron_upper_fraction": boltzmann / (1 + boltzmann),
            "nuclear": by_sign}


def odds(value):
    return value / (1 - value)


def simple_filter(off, on, window):
    ratio = odds(on) / odds(off)
    middle = math.sqrt(odds(off) * odds(on))
    return {"no_event_likelihood_ratio": ratio,
            "equal_prior_each_attempt_effective_rate_difference_per_s": math.log(ratio) / window,
            "predicted_half_window_probability": middle / (1 + middle),
            "max_single_attempt_acceptance": off / on}


def calculate(inputs):
    source = inputs["asaad2020"]
    thermal = [thermal_register(source, inputs["h_J_s"], inputs["k_B_J_per_K"], t)
               for t in source["temperatures_K"]]
    other = inputs["yu2025_other_atom"]
    off, on = other["contrast_off"], other["contrast_on"]
    window = other["accepted_no_event_window_s"]
    readings = simple_filter(off, on, window)
    coarse = simple_filter(off + other["contrast_off_width"],
                           on - other["contrast_on_width"], window)
    return {
        "asaad_conditional_register": thermal,
        "yu_other_atom": {
            "ideal_visibility_design": readings,
            "lower_odds_bound_one_printed_width_common_visibility_le_1":
                coarse["no_event_likelihood_ratio"],
            "lower_effective_rate_difference_one_printed_width_per_s":
                coarse["equal_prior_each_attempt_effective_rate_difference_per_s"],
            "estimated_down_error_reduction_if_unit_visibility": (1 - off) / (1 - on),
            "successful_windows_alone_for_8_by_10_electron_checks_s":
                window * other["shots_per_orientation"] * other["orientations_full_read"],
        }
    }


def match(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(match(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(match(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-85)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))
    data = calculate(source)
    for model in data["asaad_conditional_register"][0]["nuclear"]:
        assert 0.13 < model["p_ground_plus_7half"] < 0.137
        assert 2.995 < model["von_Neumann_entropy_bits"] < 3
    assert 3.1 < data["yu_other_atom"]["ideal_visibility_design"]["no_event_likelihood_ratio"] < 3.2
    target = HERE / "independent_results.json"
    if args.check:
        assert match(data, json.loads(target.read_text(encoding="utf-8")))
        print("3747 independent OK")
    else:
        target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
