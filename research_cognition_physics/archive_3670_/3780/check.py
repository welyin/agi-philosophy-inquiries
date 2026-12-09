"""Compare the published static and transported Ramsey envelopes for the same device."""
import argparse
from itertools import product
import json
from math import exp, hypot, isclose, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent


def corners(*parameters):
    return product(*[(value - error, value + error) for value, error in parameters])


def limits(values):
    numbers = list(values)
    return [min(numbers), max(numbers)]


def covariance(t1, t2, th):
    a, b = t1 ** -2, t2 ** -2
    c = (4 / th ** 2 - a - b) / 2
    return a, b, c


def correlation(t1, t2, th):
    a, b, c = covariance(t1, t2, th)
    return c / sqrt(a * b)


def lifetime(weight, a, b, c):
    return (weight ** 2 * a + (1 - weight) ** 2 * b + 2 * weight * (1 - weight) * c) ** -.5


def visibility(t, lifetime_, exponent):
    return exp(-(t / lifetime_) ** exponent)


def phasor_minimum(r, s):
    return max(0., r * s - sqrt((1 - r * r) * (1 - s * s)))


def phasor_bound(t1, t2, th, exponent1, exponent2):
    r = visibility(th / 2, t1, exponent1)
    s = visibility(th / 2, t2, exponent2)
    return r, s, phasor_minimum(r, s)


def any_fixed_dwell_bound(t1, t2, th, exponent1, exponent2):
    # At least one of the two exposure times cannot exceed th / 2.
    r = visibility(th, t1, exponent1)
    s = visibility(th, t2, exponent2)
    half_r, half_s, _ = phasor_bound(t1, t2, th, exponent1, exponent2)
    return min(phasor_minimum(half_r, s), phasor_minimum(r, half_s))


def field_check(v):
    keys = ["time_qd1", "time_qd2", "time_hybrid", "alpha_qd1", "alpha_qd2"]
    params = [v[key] for key in keys]
    t1, t2, th, exp1, exp2 = [row[0] for row in params]
    r, s, lower = phasor_bound(t1, t2, th, exp1, exp2)
    box = limits(phasor_bound(*row)[2] for row in corners(*params))
    maximum_rate = .5 * (1 / t1 + 1 / t2)
    measured_rate = 1 / th
    return {
        "phasor_at_half_time": [r, s], "hybrid_visibility_at_e_fold": exp(-1),
        "hybrid_visibility_lower_bound": lower, "bound_one_fit_error_box": box,
        "any_fixed_weight_conservative_bound": any_fixed_dwell_bound(t1, t2, th, exp1, exp2),
        "any_fixed_weight_lower_in_box": min(any_fixed_dwell_bound(*row) for row in corners(*params)),
        "minimum_change_in_complex_average_central": max(0., lower - exp(-1)),
        "Gaussian_proxy_min_possible_equal_dwell_time_us": 1 / maximum_rate,
        "Gaussian_proxy_extra_rms_min_if_correlated_rad_per_us": sqrt(2) * max(0., measured_rate - maximum_rate),
        "Gaussian_proxy_extra_rms_min_if_independent_rad_per_us": sqrt(2 * max(0., measured_rate ** 2 - maximum_rate ** 2)),
    }


def calculate(d):
    hold, moving = d["hold_near_zero"], d["moving_near_zero"]
    params = [hold[k] for k in ("time_qd1", "time_qd2", "time_hybrid")]
    t1, t2, th = [row[0] for row in params]
    tm, sm = moving["time"]
    ah, sh = hold["alpha_hybrid"]
    am, sa = moving["alpha"]
    a, b, c = covariance(t1, t2, th)
    weights = d["prospective_qd1_weights"]
    exponent_difference = ah - am
    fit_time_error = hypot(params[2][1], sm)
    decay = []
    for scale in d["shape_times_in_static_hybrid_units"]:
        t = scale * th
        decay.append({
            "t_us": t, "hold_fit": visibility(t, th, ah),
            "moving_fit_same_time": visibility(t, tm, am),
            "moving_fit_same_rescaled_time": visibility(scale, 1, am),
        })
    supp = d["sensitivity_supplement_3"]
    alt_ah, alt_sh = supp["alpha_hybrid"]
    return {
        "gaussian_e_fold_surrogate": {
            "half_covariance_rad2_per_us2": [a, b, c],
            "correlation": correlation(t1, t2, th),
            "correlation_one_fit_error_box": limits(correlation(*r) for r in corners(*params)),
            "independent_local_fields_proxy": {"ref": c, "site1": a-c, "site2": b-c},
            "same_range_arbitrary_positive_covariance_us": [2 / (1/t1 + 1/t2), 2 / abs(1/t1 - 1/t2)],
            "same_range_independent_local_fields_us": [lifetime(.5, a, b, min(a, b)), lifetime(.5, a, b, 0)],
            "independent_differential_fields_us": lifetime(.5, a, b, 0),
            "unequal_dwell": [
                {"qd1_weight": w, "time_us": lifetime(w, a, b, c),
                 "time_us_input_box": limits(lifetime(w, *covariance(*r)) for r in corners(*params))}
                for w in weights],
        },
        "holdout": {
            "motion_minus_hold_us": tm-th, "conditional_quadrature_error_us": fit_time_error,
            "combined_error_units_assuming_independence": abs(tm-th)/fit_time_error,
            "exponent_hold_minus_move": exponent_difference,
            "exponent_difference_fit_sigma_possible": [abs(sh-sa), sh+sa],
            "exponent_diff_over_rss": exponent_difference/hypot(sh, sa),
            "exponent_diff_over_largest_sigma": exponent_difference/(sh+sa),
            "supplement_exponent_diff_over_largest_sigma": (alt_ah-am)/(alt_sh+sa),
            "normalized_fitted_visibilities": decay,
        },
        "near_zero_distribution_free": field_check(hold),
        "50mT_distribution_free_and_Gaussian_proxy": field_check(d["hold_50mT"]),
    }


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            compare(x, y)
    else:
        assert isclose(a, b, rel_tol=1e-11, abs_tol=1e-12), (a, b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="verify the frozen result")
    args = parser.parse_args()
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    result = calculate(data)
    strong = result["50mT_distribution_free_and_Gaussian_proxy"]
    assert strong["bound_one_fit_error_box"][0] > exp(-1)
    assert result["near_zero_distribution_free"]["hybrid_visibility_lower_bound"] < exp(-1)
    assert 0 < result["gaussian_e_fold_surrogate"]["correlation"] < 1
    output = HERE / "results.json"
    if args.check:
        compare(result, json.loads(output.read_text(encoding="utf8")))
        print("3780: static/transport clock, cross-field phasor bound and fitted shape verified.")
    else:
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
