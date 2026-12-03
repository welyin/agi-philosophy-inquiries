"""Compute the three finite ADM-window JT balance predictions without external files."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def num(value):
    value = round(float(value), 10)
    return value if value else 0.0


def kernel_factor(z):
    result = np.ones_like(z)
    mask = np.abs(z) > 1e-12
    result[mask] = z[mask] / np.sinh(z[mask])
    return result


def response(first, second, duration, gap):
    y, w = first
    z, v = second
    x_left, x_right = np.sqrt(y)[:, None], np.sqrt(z)[None, :]
    # pi*(k+k'), pi*(k-k') where x=2*pi*k.
    gamma_vertex = kernel_factor((x_left + x_right) / 2) * kernel_factor((x_left - x_right) / 2)
    residual = z[None, :] - y[:, None] - gap
    a = duration * residual / (2 * math.pi)
    hann = np.sinc(a) + 0.5 * (np.sinc(a - 1) + np.sinc(a + 1))
    weights = np.outer(w * np.sinh(np.sqrt(y)), v * np.sinh(np.sqrt(z)))
    weights *= gamma_vertex * hann ** 2
    norm = float(weights.sum())
    return norm, float(np.sum(weights * residual) / norm)


def classify(centres, h, beta, duration, quadrature):
    nodes, weights = np.polynomial.legendre.leggauss(quadrature)
    windows = [(float(c * c) + h * nodes, h * weights) for c in centres]
    quantities = np.array([np.dot(w, np.sinh(np.sqrt(y))) for y, w in windows])
    # Independent antiderivative in x with dy=2x dx.
    def primitive(y):
        x = math.sqrt(y)
        return 2 * (x * math.cosh(x) - math.sinh(x))
    exact = np.array([primitive(c * c + h) - primitive(c * c - h) for c in centres])
    assert np.allclose(exact, quantities, atol=2e-11, rtol=2e-11)
    partition = math.sqrt(math.pi) * math.exp(1 / (4 * beta)) / (2 * beta ** 1.5)
    admissions = np.exp(-beta * (np.square(centres) + h)) * quantities / partition
    ratios = quantities[1:] / quantities[:-1]
    def geo(alpha):
        integrals = np.array([np.dot(w, np.exp(alpha * np.sqrt(y))) for y, w in windows])
        return integrals[1:] / integrals[:-1]
    lo, hi = -5.0, 5.0
    for _ in range(75):
        mid = (lo + hi) / 2
        if geo(mid)[0] < ratios[0]:
            lo = mid
        else:
            hi = mid
    alpha = (lo + hi) / 2
    holdout = geo(alpha)[1]
    discrepancy = math.log(holdout / ratios[1])
    min_12 = math.sqrt(centres[1] ** 2 - h) - math.sqrt(centres[0] ** 2 + h)
    max_23 = math.sqrt(centres[2] ** 2 + h) - math.sqrt(centres[1] ** 2 - h)
    max_same_log_error = abs(discrepancy) / (1 + max_23 / min_12)
    pairs = []
    for i in range(2):
        j = i + 1
        gap = centres[j] ** 2 - centres[i] ** 2
        f_kernel, f_work = response(windows[i], windows[j], duration, gap)
        r_kernel, r_work = response(windows[j], windows[i], duration, -gap)
        assert f_kernel > 0 and abs(f_kernel - r_kernel) < 2e-13
        assert abs(f_work + r_work) < 1e-12 and abs(f_work) < 2 * h
        forward, reverse = f_kernel / quantities[i], r_kernel / quantities[j]
        raw_ratio = (admissions[i] * forward) / (admissions[j] * reverse)
        assert np.isclose(forward / reverse, ratios[i])
        assert np.isclose(raw_ratio, math.exp(beta * (centres[j] ** 2 - centres[i] ** 2)))
        pairs.append({"probe_gap_in_E_units": gap, "switch_work_abs_max_on_success_in_E_units": 2 * h,
                      "mean_signed_switch_work_on_forward_success_in_E_units": num(f_work),
                      "mean_signed_switch_work_on_reverse_success_in_E_units": num(r_work),
                      "weak_response_forward_common_units": num(forward),
                      "weak_response_reverse_common_units": num(reverse),
                      "unconditioned_all_start_transition_ratio": num(raw_ratio)})
    return {"geometric_x_centres": centres, "dimensionless_Di": [num(x) for x in quantities],
            "all_start_admissions": [num(x) for x in admissions],
            "disk_band_ratios": [num(x) for x in ratios],
            "alpha_one_band_ratios": [num(x) for x in geo(1)],
            "alpha_fixed_by_first_pair": num(alpha),
            "geometry_third_band_prediction": num(holdout),
            "log_predicted_over_disk_holdout": num(discrepancy),
            "sufficient_equal_log_ratio_error_strictly_below": num(max_same_log_error),
            "independent_bidirectional_response_integrals": pairs}


def calculate():
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    settings = (data["common_y_half_width"], data["canonical_beta_times_E_unit"],
                data["window_clock_duration_times_E_unit"])
    cases = [classify(x, *settings, quadrature=32) for x in data["sets_of_x_centres"]]
    for case, centres in zip(cases, data["sets_of_x_centres"]):
        assert case == classify(centres, *settings, quadrature=48)
    return {"windows": cases, "E_unit_for_C_1": num(1 / (8 * math.pi ** 2)),
            "rates_are_leading_response_coefficients": True, "experimental_observations": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = json.dumps(calculate(), indent=2, sort_keys=True) + "\n"
    target = HERE / "results.json"
    if args.check:
        if target.read_text(encoding="utf-8") != result:
            raise SystemExit("stored results differ")
    else:
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(result)
    print("PASS 2570 " + hashlib.sha256(result.encode("utf-8")).hexdigest()[:12])
