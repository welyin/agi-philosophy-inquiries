"""Which signed displacement work can hide behind the measured sideband populations?"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def calculate_branch(mean, size, amplitude):
    q = mean / (1 + mean)
    numbers = np.arange(size)
    p = (1 - q) * q**numbers
    # The tail starts with n=size in sum p_n sqrt(q*(n+1)).
    # sqrt(size+k+1) <= sqrt(size+1) + k/(2*sqrt(size+1)).
    tail_mu = math.sqrt(q) * q**size * (
        math.sqrt(size + 1) + mean / (2 * math.sqrt(size + 1)))
    mu = np.dot(p, np.sqrt(q * (numbers + 1)))
    assert tail_mu < 1e-25 and abs(np.dot(numbers, p) - mean) < 1e-12
    c = np.sqrt(p)
    assert abs(np.dot(c[:-1] * c[1:], np.sqrt(numbers[1:])) - mu) < 1e-13
    # <0|D(alpha)|psi> = <-alpha|psi>, including vacuum normalization.
    def vacuum_overlap(displacement):
        probe = np.empty(size)
        probe[0] = math.exp(-displacement**2 / 2)
        for n in range(1, size):
            probe[n] = -displacement * probe[n-1] / math.sqrt(n)
        return float(np.dot(c, probe)**2), float(np.dot(p, probe**2))

    p_plus, thermal_plus = vacuum_overlap(amplitude)
    p_minus, thermal_minus = vacuum_overlap(-amplitude)
    expected = math.exp(-amplitude**2 / (mean + 1)) / (mean + 1)
    assert max(abs(expected - x) for x in (thermal_plus, thermal_minus)) < 1e-13
    entropy = (1 + mean) * math.log1p(mean) - mean * math.log(mean)
    return {
        "mean_quanta": mean, "max_abs_first_moment": mu,
        "max_displacement_work_out_quanta": mu**2, "remaining_at_optimum": mean - mu**2,
        "thermal_entropy_nats": entropy, "aligned_pure_entropy_nats": 0,
        "thermal_work_into_mode_at_minus_probe": amplitude**2,
        "aligned_work_into_mode_at_minus_probe": amplitude**2 - 2*amplitude*mu,
        "vacuum_plus_minus_aligned": [p_plus, p_minus],
        "vacuum_either_sign_thermal": expected, "vacuum_asymmetry_aligned": p_minus-p_plus,
        "population_above_numerical_cutoff_upper": q**size,
        "omitted_first_moment_upper": tail_mu
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inp = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    mean, error = inp["final_fit_mean_quanta"], inp["final_fit_mean_error"]
    probe = inp["new_probe"]
    branches = [
        calculate_branch(m, inp["numerical_sum_terms"], probe["trial_displacement_amplitude"])
        for m in (mean-error, mean, mean+error)
    ]
    # D = average of M minus-arm outcomes minus average of M plus-arm outcomes.
    # Sum of squared ranges = 2/M; two-sided Hoeffding bound 2 exp(-M t^2).
    halfwidth = math.sqrt(math.log(2/probe["confidence_failure_probability"])
                          /probe["shots_per_sign"])
    total_width = halfwidth + 2 * probe["maximum_per_setting_absolute_bias"]
    central_gap = branches[1]["vacuum_asymmetry_aligned"]
    assert central_gap > 2 * total_width
    result = {
        "low_central_high_mean_examples": branches,
        "central_vacuum_asymmetry_decision_threshold": central_gap/2,
        "two_sided_difference_stat_halfwidth": halfwidth,
        "difference_stat_plus_bias_halfwidth": total_width,
        "conditional_separation_verified_at_all_three_means":
            all(x["vacuum_asymmetry_aligned"]-total_width > central_gap/2
                for x in branches) and total_width < central_gap/2,
        "scope": "Countermodels for number probes and conditional force test; no inference of actual coherent power from the thermal fit."
    }
    assert result["conditional_separation_verified_at_all_three_means"]

    def rounded(x):
        if isinstance(x, dict):
            return {k: rounded(v) for k, v in x.items()}
        if isinstance(x, list):
            return [rounded(v) for v in x]
        if isinstance(x, (float, np.floating)):
            return float(format(x, ".11g"))
        return x

    path = HERE/"independent_results.json"
    result = rounded(result)
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf8"))
        print("3860 independent results verified")
    else:
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
