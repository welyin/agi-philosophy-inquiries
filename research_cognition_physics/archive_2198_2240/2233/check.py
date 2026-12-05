"""Check the published open-to-closed comparison and proposed record interventions."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def half_normal_phasor(scale):
    """Characteristic function of scale*|Z| by composite Simpson integration."""
    steps = 8192
    cut = 10
    step = cut / steps
    def integrand(z):
        return math.sqrt(2 / math.pi) * math.exp(-z*z / 2) * cmath.exp(1j*scale*z)
    summands = [(1 if i in (0, steps) else 4 if i % 2 else 2) * integrand(i*step)
                for i in range(steps+1)]
    return sum(summands) * (step/3)


def solve():
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    baseline = data["training"]["r_off"]
    baseline_pm = data["training"]["r_off_printed_pm"]
    uncorrected = data["training"]["r_open"]
    eta = data["training"]["eta_from_open_conditional_tomography"]
    measured = data["held_out"]["feedback_contrast"]
    depth = math.log(baseline / uncorrected)
    visible_variance = 2 * eta * depth
    unseen_variance = 2 * (1-eta) * depth
    def gaussian_contrast(gain, correlation=1):
        return baseline * math.exp(-(unseen_variance +
                  visible_variance*(1+gain**2-2*gain*correlation))/2)
    predicted = gaussian_contrast(1)
    stale = gaussian_contrast(1, 0)
    half = half_normal_phasor(math.sqrt(visible_variance))
    assert abs(half.real - math.exp(-visible_variance/2)) < 1e-12
    sign_optimum = predicted*abs(half)
    partial_gain = gaussian_contrast(0.5)
    assert math.isclose(gaussian_contrast(0), uncorrected)
    assert math.isclose(stale, uncorrected**2/predicted)
    assert stale < uncorrected < sign_optimum < predicted < baseline
    # Two physical symmetric two-point phase distributions with the same first moment.
    first = uncorrected / measured
    angle = math.acos(first)
    distributions = [((angle, .5), (-angle, .5)),
                     ((0, (1+first)/2), (math.pi, (1-first)/2))]
    reverse_endpoints = []
    for atoms in distributions:
        phasor = lambda n: sum(p*cmath.exp(1j*n*a) for a,p in atoms)
        assert math.isclose(abs(phasor(1))*measured, uncorrected)
        reverse_endpoints.append(measured*abs(phasor(2)))
    assert math.isclose(reverse_endpoints[0], 2*uncorrected**2/measured-measured)
    assert math.isclose(reverse_endpoints[1], measured)
    # A hidden symmetric phase can produce the constant conditional visibility
    # used in either discrete counterexample at the measured off-drive baseline.
    hidden_angle = math.acos(measured/baseline)
    assert math.isclose(baseline*math.cos(hidden_angle), measured)
    def freeze(value):
        return round(value, 10)
    return {
        "measured_setting_transfer": {
            "printed_off_open_closed": [baseline, uncorrected, measured],
            "predicted_feedback_only_from_open_and_baseline": freeze(predicted),
            "printed_observation_minus_prediction": freeze(measured-predicted),
            "vary_only_printed_baseline_pm_other_inputs_fixed":
                [freeze(uncorrected**(1-eta)*b**eta) for b in (baseline-baseline_pm, baseline+baseline_pm)],
            "gain_in_reported_contrast": freeze(measured-uncorrected),
            "no_current_information_phase_only_upper": uncorrected,
            "eta_backcalculation_not_independent": freeze(math.log(measured/uncorrected)/depth),
        },
        "prospective_stationary_gaussian": {
            "visible_phase_variance_rad2": freeze(visible_variance),
            "unseen_phase_variance_rad2": freeze(unseen_variance),
            "independent_stale_record": freeze(stale),
            "same_record_half_gain": freeze(partial_gain),
            "same_record_reversed_gain": freeze(gaussian_contrast(-1)),
            "identically_shared_record_instead_of_independent_stale": freeze(gaussian_contrast(1,1)),
            "one_sign_conditional_rotation_rad": freeze(cmath.phase(half)),
            "one_sign_optimal_contrast_for_this_fixed_encoding": freeze(sign_optimum),
        },
        "prospective_constant_conditional_radius_using_measured_best": {
            "scrambled_contrast_no_gaussian_assumption": freeze(uncorrected**2/measured),
            "sharp_reverse_gain_range_from_only_open_and_closed": [freeze(n) for n in reverse_endpoints],
            "discrete_model_hidden_phase_at_reported_baseline_rad": freeze(hidden_angle),
        },
        "units": "Contrasts use the reported scale, not photon counts, probabilities of success, or normalized Choi fidelities."
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    serialized = json.dumps(solve(), ensure_ascii=False, indent=2) + "\n"
    result_file = HERE / "results.json"
    if args.check:
        if result_file.read_text(encoding="utf-8") != serialized:
            raise SystemExit("2233 results differ")
    else:
        result_file.write_bytes(serialized.encode("utf-8"))
    print("2233 verified", hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:12])
