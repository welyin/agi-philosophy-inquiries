"""Inputs in microseconds and inverse microseconds; no fitted holdout rate."""
import argparse
import json
from math import expm1, hypot, pi
from pathlib import Path


def window(rho_early, rho_late, intrinsic):
    # Conditional on survival to the beginning of the accepted window.
    survival = 1.0
    channels = []
    for duration_us, rho in [(0.150, rho_early), (0.400, rho_late)]:
        destroyed = survival * -expm1(-duration_us * intrinsic * (1.0 + rho))
        intrinsic_decays = destroyed / (1.0 + rho)
        channels.append([intrinsic_decays, rho * intrinsic_decays])
        survival -= destroyed
    vac = sum(x[0] for x in channels)
    pick = sum(x[1] for x in channels)
    assert abs(vac + pick + survival - 1) < 1e-14
    return {"channel_counts_per_survivor": channels, "survival": survival,
            "gate_pick_over_intrinsic": pick / vac}


def matching_profile(adjust_early, rho_gate, intrinsic):
    low, high = .005, .2

    def profile(unknown):
        values = [unknown, .005] if adjust_early else [.005, unknown]
        return window(*values, intrinsic)

    assert profile(low)["gate_pick_over_intrinsic"] < rho_gate < profile(high)["gate_pick_over_intrinsic"]
    for _ in range(60):
        midpoint = (low + high) / 2
        if profile(midpoint)["gate_pick_over_intrinsic"] < rho_gate:
            low = midpoint
        else:
            high = midpoint
    unknown = (low + high) / 2
    result = profile(unknown)
    result["subwindow_pick_over_intrinsic"] = [unknown, .005] if adjust_early else [.005, unknown]
    assert abs(result["gate_pick_over_intrinsic"] - rho_gate) < 1e-14
    return result


def calculate():
    alpha = 1 / 137.035999177
    spin_singlet, width_s = 7990.9, 1.7
    triplet_theory, singlet_theory = 7.039979, 7989.6178
    lo_ratio = 4 * (pi*pi - 9) * alpha / (9*pi)
    one_loop_ratio = lo_ratio * (1 + (-10.286606 - (pi*pi/4 - 5))*alpha/pi)
    qed_ratio = triplet_theory / singlet_theory
    intrinsic, width = spin_singlet*qed_ratio, width_s*qed_ratio
    observations = {"vacuum_after_film": (7.0404, .0010, .0008),
                    "powders_corrected": (7.0396, .0012, .0011)}
    tests = {}
    for name, (value, stat, systematic) in observations.items():
        tests[name] = {"observed": value, "observed_stat_syst": [stat, systematic],
                       "observed_minus_prediction": value-intrinsic,
                       "offset_in_conditional_quadrature_widths": (value-intrinsic) / hypot(width, stat, systematic)}
    rho1, rho2 = .01049, .01582
    width1, width2 = .00008, .00009
    ratio_geometry = 340 / 200
    ratio_measured = rho2 / rho1
    ratio_width = ratio_measured*hypot(width1/rho1, width2/rho2)
    gate = {"reported_gate_us": [.150, .700], "assumed_split_us_for_counterexample": .300,
            "reported_run_weights_mean_us": [.2875, .2843], "rho_reported": [rho1, rho2],
            "conditional_fraction_pick": [r/(1+r) for r in (rho1, rho2)],
            "effective_pick_rate_transferred": [r*intrinsic for r in (rho1, rho2)],
            "ratio_and_conditional_width": [ratio_measured, ratio_width],
            "spacing_only_run2_and_width_at_fixed_geometry": [rho1*ratio_geometry, width1*ratio_geometry],
            "rate_product_ratio_given_spacings_and_width": [ratio_measured/ratio_geometry, ratio_width/ratio_geometry],
            "two_indistinguishable_gate_profiles": [matching_profile(True,rho1,intrinsic),
                                                    matching_profile(False,rho1,intrinsic)]}
    return {"units": "decay rates per us", "alpha_inverse": 1/alpha,
            "transfer_with_matching": {"leading_ratio": lo_ratio, "strict_one_loop_ratio": one_loop_ratio,
                                      "qed_ratio_2002_2003": qed_ratio,
                                      "three_transferred_values": [spin_singlet*lo_ratio, spin_singlet*one_loop_ratio, intrinsic],
                                      "last_width_from_singlet_only": width,
                                      "triplet_lifetime_ns": 1e3/intrinsic,
                                      "uncalculated_singlet_D_per_unit": .00010,
                                      "triplet_estimated_uncalculated_term": .00002},
            "independent_triplet_holdouts": tests, "powder_gate": gate}


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(x) for x in obj]
    return float(f"{obj:.12g}") if isinstance(obj, float) else obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = clean(calculate())
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert output == json.loads(path.read_text(encoding="utf-8"))
        print("3258 independent check passed")
    else:
        path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

