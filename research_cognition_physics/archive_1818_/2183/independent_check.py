"""Sharp finite-aperture two-probe bound for mirror-related centered payloads."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
G = F(667430, 10**16)
C = 299792458
RADIUS = F(1, 10)


def odd_force(x, near, far):
    return ((near-x)**-2 - (near+x)**-2) - ((far-x)**-2 - (far+x)**-2)


def derivative(x, near, far):
    return 2 * ((near-x)**-3 + (near+x)**-3 - (far-x)**-3 - (far+x)**-3)


def centered_pair(s, near, far):
    r = RADIUS
    return (s * odd_force(r, near, far) - r * odd_force(s, near, far)) / (r+s)


def support_maximum(near, far):
    r = RADIUS
    def stationarity(s):
        return odd_force(r, near, far) + odd_force(s, near, far) - (r+s)*derivative(s, near, far)
    lo, hi = F(0), r
    assert stationarity(lo) > 0 and stationarity(hi) < 0
    for _ in range(90):
        midpoint = (lo+hi)/2
        if stationarity(midpoint) > 0:
            lo = midpoint
        else:
            hi = midpoint
    # Upper affine support to the left; convexity to the right reduces it to endpoints.
    s = (lo+hi)/2
    slope = derivative(s, near, far)
    intercept = max(s*slope-odd_force(s, near, far), odd_force(r, near, far)-slope*r)
    lower = centered_pair(s, near, far)
    assert 0 <= intercept - lower < F(1, 10**23)
    for j in range(-40, 41):
        x = r*j/40
        assert odd_force(x, near, far) <= slope*x + intercept
    return s, lower, intercept


def run():
    near, far = F(1), F(2)
    s, peak, upper = support_maximum(near, far)
    w = s/(RADIUS+s)
    assert w*RADIUS + (1-w)*(-s) == 0
    second = centered_pair(s, 2*near, 2*far)
    _, alt_peak, _ = support_maximum(2*near, 2*far)
    assert 0 < second <= alt_peak
    equal_center_symmetric = centered_pair(RADIUS, near, far)
    assert equal_center_symmetric == 0
    # A payload with both configurations placing everything at the centroid also gives zero.
    assert odd_force(0, near, far) == 0
    def report(x):
        return float(f"{float(x):.12g}")
    return {
        "endpoint_radius_m": 0.1,
        "probe_distances_m": [1, 2],
        "optimal_inner_radius_m": report(s),
        "fraction_on_positive_outer_stop": report(w),
        "sharp_kernel_per_square_meter": report(peak),
        "certificate_width_per_square_meter_less_than": 1e-23,
        "branch_differential_tidal_acceleration_per_kilogram_m_per_s2": report(G * peak),
        "branch_differential_tidal_acceleration_one_joule_m_per_s2": report(G * peak / C**2),
        "two_and_four_meter_receivers_over_one_and_two_without_new_fit": report(second / peak),
        "symmetric_centered_layout_mirror_difference": report(equal_center_symmetric)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.check:
        assert result == json.loads((HERE/"independent_results.json").read_bytes())
        print("Sharp centered-source differential acceleration, affine dual witness and held-out aperture verified")
    else:
        print(json.dumps(result, indent=2))
