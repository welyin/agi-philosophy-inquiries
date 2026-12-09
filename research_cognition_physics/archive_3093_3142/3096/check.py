"""Co-weighted positivity and finite-endpoint tests for massive spin-two spectra."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def yukawa_force(x):
    return (1 + x) * math.exp(-x)


def continuum_force(x):
    # Integral of (1+mu*r)*exp(-mu*r) under a shape-6 gamma measure, x=r/L.
    return (1 + 7*x) / (1 + x)**7


def photon_kernel(force, b, lengths, n=256):
    # z=b*sinh(t), massless transverse-impulse measure = sech(t)^2 dt / b.
    def one_side(z_end):
        limit = math.asinh(z_end / b)
        samples = []
        for j in range(n+1):
            c = math.cosh(limit*j/n)
            coefficient = 1 if j in (0, n) else (4 if j % 2 else 2)
            samples.append(coefficient * force(b*c)/c**2)
        return limit * math.fsum(samples)/(3*n)
    numerator = sum(one_side(z) for z in lengths)
    denominator = sum(z/math.hypot(b,z) for z in lengths)
    return numerator / denominator


def solve_for_transfer(kernel, b, ends, radius, target):
    def transfer(scale):
        return 0.75 * photon_kernel(lambda r: kernel(scale*r), b, ends) / kernel(scale*radius)
    lo, hi = 0., 2.
    assert transfer(lo) < target < transfer(hi)
    for _ in range(60):
        mid = (lo+hi)/2
        if transfer(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def run():
    d = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    c, g = d["cassini"], d["geometry_demo"]
    radius = g["Earth_radius_AU"]
    sun = g["nominal_solar_radius_m"] / g["AU_m"]
    b = c["minimum_impact_solar_radii"] * sun
    b2 = g["second_example_impact_solar_radii"] * sun
    sc = c["geocentric_spacecraft_distance_at_conjunction_AU"] - radius
    ends = [math.sqrt(r*r-b*b) for r in (radius, sc)]
    assert abs(photon_kernel(lambda _: 1., b, ends) - 1) < 1e-10
    central = 1 + c["gamma_minus_one"]/2
    minimum = central - c["band_multiplier"] * c["reported_width"]/2
    delta = g["finite_range_support_mu_a_example"]
    records = {}
    for name, kernel in [("single_massive_pole", yukawa_force), ("strictly_continuous_gamma_shape_6", continuum_force)]:
        scale = solve_for_transfer(kernel, b, ends, radius, central)
        def force(r):
            return kernel(scale*r)
        earth = force(radius)
        match = 0.75 * photon_kernel(force, b, ends) / earth
        shape = 0.75 * photon_kernel(force, b2, ends) / earth
        assert abs(match-central) < 1e-9
        for impact in (b,b2):
            assert abs(photon_kernel(force, impact, ends, 1024) - photon_kernel(force, impact, ends)) < 1e-9
        records[name] = {
            "mu_or_inverse_L_per_AU": scale,
            "range_or_L_AU": 1/scale,
            "slow_kernel_at_Earth": earth, "light_response_calibrated_at_closest_impact": match,
            "light_response_at_second_impact_without_refit": shape,
            "slow_a_times_r_squared_at_inner_radius_over_Earth": force(g["inner_comparison_radius_AU"])/earth
        }
    return {
        "massive_vs_massless_trace_subtractions": [1/3, 1/2],
        "massive_light_factor_after_same_kernel_slow_calibration": 0.75,
        "PPN_light_central_and_registered_lower": [central, minimum],
        "common_kernel_massive_fraction_upper": 4*(1-minimum),
        "conditional_Da_mua_max": delta,
        "support_restricted_fraction_upper": (1-minimum) / (1-0.75/yukawa_force(delta)),
        "impact_pair_AU": [b,b2],
        "endpoint_z_AU": ends,
        "positive_models_with_no_zero_mass_atom": records
    }


def close(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(close(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(close(a, b) for a,b in zip(x,y))
    return math.isclose(x, y, rel_tol=1e-10, abs_tol=5e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = run()
    path = HERE / "results.json"
    if args.write:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    elif args.check:
        assert close(result, json.loads(path.read_text(encoding="utf-8")))
        print("3096: spin-2 projections, gamma-mixture calibration and finite-path transfers verified")
    else:
        print(json.dumps(result, indent=2))
