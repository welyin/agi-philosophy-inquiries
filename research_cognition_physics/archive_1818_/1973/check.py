"""R1973. Run with --write to regenerate; --check compares the frozen values."""
from __future__ import annotations

import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def endpoints(pair):
    center, error = pair
    return center - error, center + error


def quadrature_check(phase_degrees):
    # One time-reversed, peaked-phasor current in a reciprocal test field.
    # Source contraction is bilinear; mechanical work conjugates the current.
    field = (0.7 + 0.4j, -0.5 + 0.8j, 0.3 - 0.2j)
    current = (0.4 - 0.6j, 0.9 + 0.1j, -0.2 + 0.5j)
    amplitude = sum(e * j for e, j in zip(field, current)) / 4
    reverse = tuple(-j.conjugate() for j in current)
    input_power = 1.7
    charge_ratio = -0.8

    def mean_work(phase):
        drive = math.sqrt(input_power) * cmath.exp(1j * phase)
        return 0.5 * (charge_ratio * drive * sum(
            e * j.conjugate() for e, j in zip(field, reverse)
        )).real

    phases = [math.radians(d) for d in phase_degrees]
    assert len(phases) == 4 and all(
        math.isclose(p, i * math.pi / 2) for i, p in enumerate(phases)
    )
    expected = 2 * abs(charge_ratio * amplitude) * math.sqrt(input_power)
    worst_variance_error = 0.0
    for offset in (0.0, 0.43, -1.08, 2.19):
        work = [mean_work(p + offset) for p in phases]
        amplitude_measured = math.hypot((work[0] - work[2]) / 2,
                                        (work[1] - work[3]) / 2)
        assert math.isclose(amplitude_measured, expected, abs_tol=1e-14)
        assert abs(sum(work)) < 1e-14
        err = abs(sum(x*x for x in work) / 4 - expected**2 / 2)
        worst_variance_error = max(worst_variance_error, err)
    assert worst_variance_error < 1e-14
    return {"charge_ratio_signed": charge_ratio, "norm_work": expected,
            "random_phase_second_moment": expected**2 / 2,
            "number_of_unknown_phase_offsets_tested": 4}


def passive_networks():
    networks = {"reciprocal_exchange": [1, 0, 2], "lossless_circulator": [1, 2, 0]}
    result = {}
    for label, destination in networks.items():
        assert sorted(destination) == [0, 1, 2]  # permutation = lossless unitary
        matrix = [[int(destination[col] == row) for col in range(3)] for row in range(3)]
        result[label] = {"matrix_output_by_input": matrix,
                         "forward_power_gain": matrix[1][0]**2,
                         "reverse_power_gain": matrix[0][1]**2}
    assert result["lossless_circulator"]["reverse_power_gain"] == 0
    assert result["reciprocal_exchange"]["reverse_power_gain"] == 1
    return result


def evaluate(data):
    actual = data["project8"]
    design = data["design_only"]
    port, eport = actual["received_power_fW"]
    loss, eloss = actual["longest_segment_loss_fW"]
    port_box = endpoints([port, eport])
    loss_box = endpoints([loss, eloss])
    def trial(pin, power):
        return 2 * math.sqrt(pin * power)

    proposals = []
    for pin in design["incident_powers_fW"]:
        proposals.append({"incident_fW": pin, "matched_half_difference_fW": trial(pin, port),
                          "matched_box_fW": [trial(pin, p) for p in port_box],
                          "random_phase_second_moment_fW2": 2 * pin * port,
                          "all_loss_substitution_fW": trial(pin, loss),
                          "all_loss_box_fW": [trial(pin, p) for p in loss_box]})
    tol = design["absolute_quadrature_norm_error_fW"]
    overlap = design["minimum_combined_amplitude_overlap"]
    pfrac = design["fractional_incident_power_error"]
    def broaden(box):
        return [overlap * trial(1 - pfrac, box[0]) - tol,
                trial(1 + pfrac, box[1]) + tol]

    matched, substituted = broaden(port_box), broaden(loss_box)
    assert matched[1] < substituted[0]
    observed, observed_err = actual["frequency_ratio_observed"]
    predicted, predicted_err = actual["frequency_ratio_expected"]
    return {"passive": {
        "received_over_loss": port / loss,
        "received_over_loss_box": [port_box[0]/loss_box[1], port_box[1]/loss_box[0]],
        "loss_over_port_dB": 10 * math.log10(loss/port),
        "peak_ratio_difference": observed - predicted,
        "ratio_difference_in_reported_observed_errors": (observed - predicted)/observed_err,
        "peak_ratio_boxes_overlap": max(observed-observed_err, predicted-predicted_err)
                                   <= min(observed+observed_err, predicted+predicted_err)},
        "prospective": proposals, "one_fW_with_design_tolerances": {
            "matched_box_fW": matched, "all_loss_box_fW": substituted,
            "strict_separation_fW": substituted[0] - matched[1]},
        "complex_mode_check": quadrature_check(design["four_phase_degrees"]),
        "counterexample": passive_networks()}


def round_tree(obj):
    if isinstance(obj, dict):
        return {key: round_tree(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [round_tree(value) for value in obj]
    return round(obj, 11) if isinstance(obj, float) else obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = round_tree(evaluate(json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))))
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    target = HERE / "results.json"
    if args.write:
        target.write_text(rendered, encoding="utf-8")
    elif result != json.loads(target.read_text(encoding="utf-8")):
        raise SystemExit("1973 results mismatch")
    print("1973", hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:12])
