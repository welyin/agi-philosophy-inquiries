"""Forward prediction of the heat-line width; energies in keV and times in fs."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GAUSSIAN_FWHM = math.sqrt(8 * math.log(2))


def heat_predictions(half_span, stopping_time, lifetime, response_width, order=144):
    ratio = stopping_time / lifetime
    assert ratio > 1
    sigma = response_width / GAUSSIAN_FWHM
    # Positive half of the intrinsic recoil line. Symmetry is restored in
    # response(). Integrals over the full distribution already sum to one.
    nodes, weights = np.polynomial.legendre.leggauss(order)
    z = (nodes + 1) / 2
    shift = half_span * z
    prob = weights / 2 * ratio / (ratio - 1) * (1 - z ** (ratio - 1))
    assert abs(prob.sum() - 1) < 1e-7

    def response(x):
        sides = np.exp(-0.5 * ((x - shift) / sigma) ** 2)
        sides += np.exp(-0.5 * ((x + shift) / sigma) ** 2)
        return np.dot(prob, sides) / 2

    lo, hi = 0.0, half_span + 6 * sigma
    for _ in range(55):
        mid = (lo + hi) / 2
        if response(mid) > response(0) / 2:
            lo = mid
        else:
            hi = mid
    halfmax_width = lo + hi

    # Fit a free-amplitude centred Gaussian to the continuous density by
    # unweighted integrated squared error on the real line. After profiling
    # amplitude the objective is the squared Gaussian overlap / its L2 norm.
    def overlap_score(s_fit):
        var = sigma ** 2 + s_fit ** 2
        factor = np.dot(prob, np.exp(-shift ** 2 / (2 * var)))
        return s_fit / var * factor ** 2

    left, right = sigma / 2, sigma + half_span
    for _ in range(75):
        p, q = (2 * left + right) / 3, (left + 2 * right) / 3
        if overlap_score(p) < overlap_score(q):
            left = p
        else:
            right = q
    l2_width = GAUSSIAN_FWHM * (left + right) / 2
    intrinsic_var = half_span ** 2 / 3 * ratio / (ratio + 2)
    assert math.isclose(np.dot(prob, shift**2), intrinsic_var, rel_tol=1e-8)
    intrinsic_halfmax = 2 * half_span * 2 ** (-1 / (ratio - 1))
    return {
        "D_over_tau": ratio,
        "rms_gamma_shift_keV": math.sqrt(intrinsic_var),
        "true_density_half_max_width_keV": halfmax_width,
        "gaussian_full_sample_likelihood_width_keV":
            GAUSSIAN_FWHM * math.sqrt(sigma ** 2 + intrinsic_var),
        "gaussian_continuous_least_squares_width_keV": l2_width,
        "intrinsic_half_max_width_keV": intrinsic_halfmax,
        "quadrature_of_fwhm_approximation_keV":
            math.hypot(response_width, intrinsic_halfmax),
    }


def solve(c):
    ref = c["calibration"]
    held = c["held_out"]
    span = c["E_gamma_keV"] * math.sqrt(2*c["recoil_kinetic_keV"]/c["Li_rest_keV"])
    tau, dtau = c["external_lifetime_fs"], c["external_lifetime_error_fs"]
    stopping = c["stopping_model_D_fs"]
    width, dw = ref["response_fwhm_keV"], ref["response_width_error_keV"]
    center = heat_predictions(span, stopping, tau, width)
    fine = heat_predictions(span, stopping, tau, width, 208)
    for key in center:
        assert abs(center[key] - fine[key]) < 5e-6
    corners = [heat_predictions(span, stopping, t, w)
               for t in (tau-dtau, tau+dtau) for w in (width-dw, width+dw)]
    var0 = (width / GAUSSIAN_FWHM) ** 2
    max_var = span ** 2 / 3
    nominal = {key: [min(row[key] for row in corners), max(row[key] for row in corners)]
               for key in center if "width_keV" in key}
    # This second-moment inversion is only meaningful if the reported Gaussian
    # width actually represents the full-sample variance at both energies.
    apparent_var = (held["gaussian_fit_width_keV"]/GAUSSIAN_FWHM)**2 - var0
    fraction = apparent_var / max_var
    return {
        "zero_delay_full_Doppler_span_keV": 2*span,
        "center_prediction": center,
        "corner_sensitivity_not_confidence_interval": nominal,
        "Gaussian_second_moment_width_limits_keV":{
            "complete_slowdown_before_emission": width,
            "all_emit_at_initial_velocity": GAUSSIAN_FWHM*math.sqrt(var0 + max_var)},
        "holdout_minus_prediction_keV":{
            key: held["gaussian_fit_width_keV"] - center[key] for key in (
                "gaussian_continuous_least_squares_width_keV",
                "gaussian_full_sample_likelihood_width_keV",
                "true_density_half_max_width_keV")},
        "effective_D_over_tau_if_measured_width_is_second_moment":
            2*fraction/(1-fraction),
    }


def tidy(value):
    if isinstance(value, dict):
        return {key: tidy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [tidy(item) for item in value]
    return round(float(value), 5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    result = tidy(solve(cfg))
    dest = HERE/"results.json"
    if args.check:
        assert result == json.loads(dest.read_text(encoding="utf8"))
        print("3885 heat-line predictions and estimator checks verified")
    else:
        dest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
