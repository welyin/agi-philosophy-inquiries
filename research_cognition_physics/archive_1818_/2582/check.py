"""Opposite angular channels, a known RN deposition, and finite scattergram budgets."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
D = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def integrate_unit(function):
    nodes, weights = np.polynomial.legendre.leggauss(40)
    return float(weights @ function((nodes + 1) / 2)) / 2


def trace_from_metric(ell, radius, eta, amplitude=0.0):
    # y=1-r_plus/r makes dr/r^2 = dy/r_plus. Integration by parts gives I0.
    def integrand(y):
        base = y * (1 - eta + eta * y)
        bump = amplitude * y * (1 - y) ** 3 * (1 - 3 * y)
        return base + bump + ell * (ell + 1)
    return integrate_unit(integrand) / radius


def finite_band_tail(ell, radius_lower, eta_max, lo, hi):
    bending = ell * (ell + 1)
    upper = bending + 2
    constant = 1.25 * math.log1p(upper) + 2 * math.asinh(1) * math.sqrt(upper / (1 - eta_max)) + upper / 2
    slope = 2.5 + 2 * math.sqrt(upper)
    low = 2 * lo * (constant + slope * (math.log(1 / (lo * radius_lower)) + 1))
    high = (bending + 0.5) ** 2 / (4 * hi * radius_lower**2)
    return 2 * low / math.pi, 2 * high / math.pi


def log_estimator(gamma, stop):
    # Averaging H_N times the all-reflected click for log-weighted burst sizes.
    return sum((1 - gamma) ** n / n for n in range(1, stop + 1))


def fmt(x):
    return float(f"{x:.12g}")


def compute():
    r = D["r_plus_over_reference"]
    eta = D["r_minus_over_r_plus"]
    outputs = [trace_from_metric(l, r, eta) for l in range(3)]
    i0, i1, i2 = outputs
    j = (i1 - i0) / 2
    kappa = 3 * i0 - j
    assert np.allclose(outputs, [5 / 12, 29 / 12, 77 / 12])
    assert np.isclose(i2, 3 * i1 - 2 * i0)
    assert np.isclose(kappa, (1 - eta) / (2 * r))

    mass = r * (1 + eta) / 2
    q2 = eta * r**2
    deposited = D["deposited_geometric_mass_over_reference"]
    new_mass = mass + deposited
    new_radius = new_mass + math.sqrt(new_mass**2 - q2)
    new_ratio = q2 / new_radius**2
    new_i = [trace_from_metric(l, new_radius, new_ratio) for l in range(2)]
    new_j = (new_i[1] - new_i[0]) / 2
    assert np.isclose(new_j, 1 / new_radius)
    assert np.isclose(2 * new_mass, new_radius + q2 / new_radius)

    bump = D["metric_deformation_amplitude"]
    alternative = [trace_from_metric(l, r, eta, bump) for l in range(3)]
    assert np.allclose(alternative, outputs)
    alternative_kappa = (1 - eta + bump) / (2 * r)
    omega = D["held_out_frequency_times_reference"]
    emission = lambda k: 1 / math.expm1(2 * math.pi * omega / k)
    band = D["finite_band"]
    low_r = min(band["radius_over_reference_prior"])
    tail = [finite_band_tail(l, low_r, band["maximum_horizon_ratio"],
                             *band["omega_reference_bounds"]) for l in range(2)]
    tail_total = [sum(t) for t in tail]
    e = band["example_in_band_integral_absolute_error_times_reference"]
    # Estimates below use the band integral plus the midpoint of the nonnegative tail bracket.
    e0, e1 = (e + value / 2 for value in tail_total)
    k_error = 3.5 * e0 + 0.5 * e1
    assert k_error < (alternative_kappa - kappa) / 2
    gamma, nmax = 0.2, 30
    exposure = log_estimator(gamma, nmax)
    gap = -math.log(gamma) - exposure
    gap_bound = (1 - gamma) ** (nmax + 1) / ((nmax + 1) * gamma)
    assert 0 < gap < gap_bound
    return {
        "angular_trace_integrals_times_ref_ell012": [fmt(x) for x in outputs],
        "inverse_radius_times_ref": fmt(j),
        "rn_surface_gravity_times_ref": fmt(kappa),
        "deformed_family_same_trace_surface_gravity_times_ref": fmt(alternative_kappa),
        "conditional_emitted_occupation_divided_by_measured_transmission": [
            fmt(emission(kappa)), fmt(emission(alternative_kappa))],
        "after_deposition": {"r_plus_over_ref": fmt(new_radius),
                             "area_change_over_initial_area": fmt(new_radius**2 / r**2 - 1),
                             "inverse_radius_times_ref": fmt(new_j),
                             "two_trace_integrals_times_ref": [fmt(x) for x in new_i]},
        "finite_band_missing_low_high_times_ref_ell01": [[fmt(v) for v in row] for row in tail],
        "integral_estimator_half_errors_times_ref": [fmt(e0), fmt(e1)],
        "inverse_radius_half_error_times_ref": fmt((e0 + e1) / 2),
        "rn_surface_gravity_half_error_times_ref": fmt(k_error),
        "fixed_frequency_burst_example": {"gamma": gamma, "maximum_exposures": nmax,
                                          "log_bias": fmt(gap), "upper_bound": fmt(gap_bound)}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = json.dumps(compute(), ensure_ascii=False, indent=2) + "\n"
    target = HERE / "results.json"
    if args.check:
        assert target.read_text(encoding="utf-8") == payload
    else:
        target.write_text(payload, encoding="utf-8")
    print("2582 primary OK", hashlib.sha256(payload.encode()).hexdigest()[:12])
