"""Number-resolved double-rail coherence test for Wang et al., using their Fig. 3b rows."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def changed_basis(single, pairs):
    """Exterior square of a four-mode one-electron unitary."""
    return np.array([
        [single[i, k] * single[j, l] - single[i, l] * single[j, k]
         for k, l in pairs] for i, j in pairs
    ])


def observations(rho, transmission, phases):
    pairs = list(itertools.combinations(range(4), 2))
    split = [i for i, (a, b) in enumerate(pairs) if a < 2 <= b]
    c, s = math.sqrt(transmission), math.sqrt(1 - transmission)
    mixer = np.array([[c, s], [-s, c]])
    probabilities = []
    for phi in phases:
        phase = np.diag([np.exp(1j * phi), 1.0])
        transformed = changed_basis(np.kron(mixer @ phase, np.eye(2)), pairs)
        probabilities.append(np.diag(transformed @ rho @ transformed.conj().T)[split].real.sum())
    return np.array(probabilities)


def compute(inputs):
    source, plan = inputs["source"], inputs["future_test_only"]
    tables = read(HERE / source["local_extract"])
    rows = np.array(tables[source["key"]])
    estimates = []
    k = plan["source_sensitivity_halfwidths"]
    for delay, low, split, high, err in rows:
        p, q = low / 100, high / 100
        eps = k * err / 100
        lost = 1 - (low + split + high) / 100
        smaller, larger = sorted((p, q))
        to_smaller = min(lost, (larger + lost - smaller) / 2)
        estimates.append({
            "delay_periods": int(delay), "observed_percent_LL_LU_UU": [low, split, high],
            "published_std_error_points": err,
            "unclassified_probability": lost,
            "coherence_upper": math.sqrt(p * q),
            "upper_allowing_all_unclassified_to_be_true_doubles": math.sqrt(
                (smaller + to_smaller) * (larger + lost - to_smaller)),
            "sensitivity_box_for_upper": [
                math.sqrt(max(0, p - eps) * max(0, q - eps)),
                math.sqrt(min(1, p + eps) * min(1, q + eps))
            ]
        })
    center = next(row for row in estimates if row["delay_periods"] == 0)
    low, split, high = np.array(center["observed_percent_LL_LU_UU"]) / 100
    cap = math.sqrt(low * high)
    n = plan["phase_settings"]
    theta = 2 * math.pi * np.arange(n) / n
    # Modes in order L0,L1,U0,U1. Doubles are (0,1) and (2,3).
    # The single #2 split branch supplies deliberately nonzero first harmonic
    # at an unbalanced analyzer by coherently mixing a split and a double.
    a = np.zeros(6, complex)
    a[[0, 2, 5]] = [math.sqrt(low), math.sqrt(split) * np.exp(0.7j), math.sqrt(high) * np.exp(-0.42j)]
    pure = np.outer(a, a.conj())
    pinched = np.diag(np.diag(pure))
    max_error = 0.0
    max_false = 0.0
    largest_first = 0.0
    for t in [0.11, 0.46, 0.5, 0.54, 0.83]:
        out = observations(pure, t, theta)
        got = -np.mean(out * np.exp(-2j * theta)) / (2 * t * (1 - t))
        max_error = max(max_error, abs(got - pure[0, 5]))
        largest_first = max(largest_first, 2 * abs(np.mean(out * np.exp(-1j * theta))))
        erased = observations(pinched, t, theta)
        max_false = max(max_false, abs(np.mean(erased * np.exp(-2j * theta))))
    assert max_error < 1e-12 and max_false < 1e-12 and largest_first > 0.01
    phase_options = {}
    for name, sign in [("plus", 1), ("minus", -1), ("erased", 0)]:
        state = pinched.copy()
        state[0, 5] = state[5, 0] = sign * cap
        assert np.linalg.eigvalsh(state).min() > -1e-12
        assert np.allclose(np.diag(state), np.diag(pinched))
        obs = observations(state, 0.5, theta)
        phase_options[name] = {"expected_split": list(obs),
                               "oriented_second_harmonic": -2 * np.mean(obs * np.cos(2 * theta))}
    t_min, t_max = plan["analyzer_T_range"]
    transfer_min = min(4 * t * (1 - t) for t in (t_min, t_max))
    power_floor = (transfer_min * center["sensitivity_box_for_upper"][0]
                   * plan["minimum_modulus_of_effective_pair_overlap_for_power_estimate"]
                   * math.cos(2 * plan["maximum_phase_origin_error_rad_for_oriented_test"]))
    stat = math.sqrt(math.log(4 / plan["joint_tail_probability"]) / (8 * plan["offers_per_setting"]))
    total = stat + plan["max_each_setting_additive_probability_error"]
    required = math.floor(math.log(4 / plan["joint_tail_probability"]) /
                          (8 * (power_floor / 2 - plan["max_each_setting_additive_probability_error"]) ** 2)) + 1
    assert power_floor > 2 * total and n == 8
    return {"figure3_delay_rows": estimates,
            "additional_real_setting_counts": {key: len(tables[key]) for key in
                                                source["one_electron_data_keys"] + source["additional_pair_keys"]},
            "matched_wavepackets_example": {
                "slater_overlap": float(np.prod(plan["successive_slater_packet_overlap_singular_values_example"])),
                "one_orthogonal_mode": 0.0},
            "examples_with_identical_original_data": phase_options,
            "wedge_checks": {"max_complex_error": float(max_error), "max_erased_spurious_fourier": float(max_false),
                             "largest_interfering_first_harmonic": float(largest_first)},
            "prospective_precision": {"transfer_minimum": transfer_min,
                "aligned_signal_minimum_for_specified_saturated_candidates": power_floor,
                "joint_Hoeffding_each_quadrature": stat, "total_error_each_quadrature": total,
                "min_offers_per_phase_for_disjoint_zero_and_aligned_signal_bands": required,
                "offers_in_planned_scan": n * plan["offers_per_setting"]},
            "estimated_pi_length_nm": math.pi * plan["hbar_meV_ps"] * source["sound_speed_um_per_ns"] / source["estimated_energy_meV"]}


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 12)
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(compute(read(HERE / "independent_inputs.json")))
    target = HERE / "independent_results.json"
    if args.check:
        if read(target) != result:
            raise SystemExit("stored result differs")
        print("3802 independent verified")
    else:
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
