"""Recompute Reed's mechanical first moments, finite plate readout, and the separately published bias protocol."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def phase_moments(data):
    epsilon = data["half_digit_for_entries_used"]
    dimension = data["tomography_dimension"]
    length = 2 * data["zero_point_fm"]
    moments = []
    for state in data["mechanical_preparations"]:
        p0, p1, p2 = state["p012"]
        r01, r12 = state["real_01_12"]
        partial = length * (r01 + math.sqrt(2) * r12)
        tail_pop = 1 - p0 - p1 - p2 + 3 * epsilon
        # For n>=3, positivity bounds |rho[n,n-1]| by sqrt(p_n p_{n-1}).
        tail = math.sqrt((dimension - 1) * tail_pop * (1 - p0 - p1 + 2 * epsilon))
        error = length * (tail + epsilon * (1 + math.sqrt(2)))
        moments.append({"label": state["label"], "partial_mean_fm": partial,
                        "max_missing_probability": tail_pop,
                        "mean_interval_fm_in_reported_fit": [partial - error, partial + error]})
    lower = moments[0]["mean_interval_fm_in_reported_fit"][0] - moments[1]["mean_interval_fm_in_reported_fit"][1]
    assert lower > 1
    return {"states": moments, "minimum_label3_minus_label4_fm_in_fit": lower}


def even_response(carrier, gap, amplitude, participation):
    def frequency(displacement):
        return carrier / math.sqrt(1 + participation * displacement / (gap - displacement))
    return frequency(amplitude) + frequency(-amplitude) - 2 * carrier


def plate_predictions(data, design):
    carrier = data["carrier_MHz"]
    zero_point = data["zero_point_fm"]
    amplitude = design["one_sided_displacement_nm"]
    g0, error = data["coupling_Hz"], data["quoted_coupling_error_Hz"]
    slope = g0 / zero_point  # 1 Hz/fm = 1 MHz/nm
    candidates = []
    for gap in design["candidate_gaps_nm"]:
        p = 2 * gap * slope / carrier
        low, high = [p * (g0 + offset) / g0 for offset in (-error, error)]
        assert 0 < low < high < 1 and amplitude < gap
        a, b = amplitude / (gap - amplitude), amplitude / (gap + amplitude)
        critical = (a**(2/3) - b**(2/3)) / (a * b**(2/3) + b * a**(2/3))
        options = [low, high]
        if low < critical < high:
            options.append(critical)
        values = [even_response(carrier, gap, amplitude, x) for x in options]
        candidates.append({"gap_nm": gap, "participation": p,
                           "finite_even_response_MHz": even_response(carrier, gap, amplitude, p),
                           "quoted_coupling_range_response_MHz": [min(values), max(values)]})
    candidates.sort(key=lambda row: row["finite_even_response_MHz"])
    separation = candidates[1]["quoted_coupling_range_response_MHz"][0] - candidates[0]["quoted_coupling_range_response_MHz"][1]
    dx = design["per_setting_absolute_displacement_error_nm"]
    max_slope = (g0 + error) / zero_point / (1 - (amplitude + dx) / min(design["candidate_gaps_nm"]))**2
    error_bound = 4 * (max_slope * dx + design["per_point_carrier_error_MHz"])
    assert separation > 2 * error_bound
    return {"coupling_slope_MHz_per_nm": slope, "coupling_only_error_MHz_per_nm": error / zero_point,
            "gap_over_participation_nm": carrier / (2 * slope), "candidates": candidates,
            "minimum_intervals_separation_MHz": separation,
            "single_trial_group_absolute_error_bound_MHz": error_bound,
            "remaining_separation_with_test_errors_MHz": separation - 2 * error_bound}


def compute(data):
    reed, andrews = data["reed"], data["andrews_2015"]
    omega = 2 * math.pi * reed["mechanical_MHz"] * 1e6
    mass = data["planck_J_s"] / (4 * math.pi * omega * (reed["zero_point_fm"] * 1e-15)**2)
    carrier_change = (andrews["microwave_output_GHz"] - andrews["microwave_input_GHz"]) * 1e3
    mechanical_change = andrews["approx_mechanical_frequency_change_MHz"]
    return {"round": data["round"], "mode_mass_kg": mass, "mode_spring_N_per_m": mass * omega**2,
            "phase_readout": phase_moments(reed),
            "conditional_geometry": plate_predictions(reed, data["planar_test_design"]),
            "separate_2015_setup": {"carrier_change_MHz": carrier_change,
                                    "mechanical_level_change_over_carrier_change": mechanical_change / carrier_change,
                                    "one_quantum_level_change_J": data["planck_J_s"] * mechanical_change * 1e6}}


def equal(saved, calculated):
    if isinstance(calculated, dict):
        return saved.keys() == calculated.keys() and all(equal(saved[k], v) for k, v in calculated.items())
    if isinstance(calculated, list):
        return len(saved) == len(calculated) and all(equal(a, b) for a, b in zip(saved, calculated))
    return math.isclose(saved, calculated, rel_tol=1e-11, abs_tol=1e-45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = compute(json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8")))
    target = HERE / "independent_results.json"
    if args.write:
        target.write_text(json.dumps(values, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        assert equal(json.loads(target.read_text(encoding="utf-8")), values)
        print("3908 independent OK")
