"""Finite-mirror heat-source limits; frequencies are peak Fourier amplitudes."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(relative):
    return json.loads((HERE / relative).read_text(encoding="utf-8"))


def harmonic(samples, harmonic_index):
    count = len(samples)
    # Midpoints avoid assigning an extremizing waveform a convention at a jump.
    times = [(i + 0.5) / count for i in range(count)]
    return abs(2 * sum(value * cmath.exp(-2j * math.pi * harmonic_index * t)
                       for t, value in zip(times, samples)) / count)


def check_waveforms():
    n = 16384
    times = [(i + 0.5) / n for i in range(n)]
    cosine = [math.cos(4 * math.pi * t) for t in times]
    ideal_switch = [1 if math.cos(8 * math.pi * t) > 0 else -1 for t in times]
    assert abs(harmonic(cosine, 2) - 1) < 1e-12
    assert abs(harmonic(ideal_switch, 4) - 4 / math.pi) < 2e-7
    assert abs(harmonic([3 + v for v in ideal_switch], 4) - harmonic(ideal_switch, 4)) < 1e-13
    # Two real rectangular visits; choose odd half-period dwell and matching phase.
    index = 60
    starts = [3 / index, 21 / index]
    stops = [s + 0.5 / index for s in starts]
    weight = 2j * math.pi * index
    amplitude = abs(2 * sum((cmath.exp(-weight * s) - cmath.exp(-weight * e)) / weight
                            for s, e in zip(starts, stops)))
    assert abs(amplitude - 4 / (math.pi * index)) < 1e-14


def compute():
    inputs = load("inputs.json")
    prior = load(inputs["geometry_from"])
    heat = load(inputs["heat_model"])
    check_waveforms()
    guard = inputs["guard"]
    table = inputs["table_I_and_text"]
    mass = guard["receiver_max_kg"]
    c = inputs["c_m_s"]
    gravity = inputs["G_SI"]
    assert prior["table_I"]["mirror_kg"] + .010 < mass
    rotor_radius = math.hypot(table["disk_diameter_m"] / 2, table["disk_height_m"] / 2)
    mirror_radius = math.hypot(table["mirror_radius_m"], table["mirror_length_m"] / 2)
    assert rotor_radius < guard["source_ball_radius_m"]
    assert mirror_radius < guard["target_ball_radius_m"]
    assert guard["center_min_m"] < prior["table_I"]["horizontal_distance_m"]
    separation = guard["center_min_m"] - guard["target_ball_radius_m"] - guard["source_ball_radius_m"]
    assert abs(separation - 0.80) < 1e-14
    response = gravity * mass / (separation**2 * c**2)
    # B is the absolute instantaneous bound on the zero-baseline signed force.
    B_per_joule = 2 * response
    signed = 4 * B_per_joule / math.pi
    packet = signed / 2
    diameter = 2 * guard["source_ball_radius_m"]
    localized = signed * min(1, diameter / separation)
    target_N = inputs["target_peak_pN"] * 1e-12
    lower = target_N / signed
    visits = inputs["maximum_fixed_site_payment_refund_pairs"]
    turns = inputs["complete_rotations_per_block"]
    index = 3 * turns
    sparse = 2 * visits * B_per_joule / (math.pi * index)
    measured = prior["table_IV"][-1]
    simultaneous = math.hypot(measured[2], measured[5]) * 1e-12 / math.sqrt(2)
    assert simultaneous > target_N * math.pi / 4
    assert math.isclose(heat["units"]["illustrative_K_in_J"], 1)
    examples = {str(U): signed * U for U in inputs["example_heat_J"]}
    p_hot = prior["proposed"]["ready_hot_fraction"]
    hot = p_hot[0] / p_hot[1]
    illustrative_gap = inputs["Boltzmann_J_per_K"] * inputs["optional_Gibbs_thermometer_K"] * math.log((1-hot)/hot)
    return {
        "geometry_m": {"mirror_substrate_nominal_enclosing_radius":mirror_radius,
                       "rotor_disk_nominal_enclosing_radius":rotor_radius,
                       "assumed_all_elements_minimum":separation},
        "force_peak_N_per_J": {"arbitrary_signed_balanced":signed,
                              "same_nonnegative_packet":packet,
                              "signed_inside_convex_source_ball":localized,
                              "two_fixed_site_payment_refunds_over_60_cycles":sparse},
        "9pN_necessary_heat_J": {"arbitrary_signed_balanced":lower,
                                "same_nonnegative_packet":target_N / packet,
                                "signed_inside_convex_source_ball":target_N / localized,
                                "two_fixed_site_payment_refunds_over_60_cycles":target_N / sparse},
        "least_each_sign_kg_for_9pN_general_bound":lower / c**2,
        "signed_cap_examples_peak_N_at_input_J":examples,
        "2180_with_independently_supplied_300_K_Gibbs_scale":{
            "one_gap_J":illustrative_gap, "one_gap_peak_force_cap_N":signed * illustrative_gap},
        "table_IV_same_run_last_row": {"f_Hz":measured[0], "two_peak_pN":measured[2],
                                      "three_peak_pN":measured[5],
                                      "minimum_RMS_without_DC_N":simultaneous,
                                      "necessary_J_from_both_peaks":simultaneous / B_per_joule},
        "conventions": {"complex_coefficient_to_peak":2, "sinusoid_peak_to_rms":1 / math.sqrt(2),
                        "sparse_pairs":visits, "target_cycles_per_block":index}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = compute()
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if args.check:
        assert load("results.json") == json.loads(text)
    else:
        (HERE / "results.json").write_text(text, encoding="utf-8")
    print("2183 heat-source envelope PASS", hashlib.sha256(text.encode()).hexdigest()[:12])
