"""Two apertures of a spherical lens with independently fixed enclosed masses."""
import argparse
import hashlib
import json
from math import asinh, sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent
K = 0.8  # held-out impact parameter in units of the first
THETA = 2.95  # E325 Einstein angle, arcsec; only sets the example's angular scale
CORE = 0.5  # mass units of one exterior annulus, all core mass within K
X_BAR = 0.32
HALF_WIDTH = 0.004
X_OUT, X_IN = 0.07, 0.86


def fraction(radius, impact):
    if radius <= impact:
        return 1.
    return 1. - sqrt(1. - (impact/radius)**2)


def radius_from_x(x):
    return 1./sqrt(x*(2.-x))


def small_aperture(x):
    return 1.-sqrt(1.-K*K*x*(2.-x))


def antiderivative(x):
    z = 1.-x
    a = 1.-K*K
    return x + 0.5*(z*sqrt(a+K*K*z*z) + a/K*asinh(K*z/sqrt(a)))


def band(x):
    lo, hi = x-HALF_WIDTH, x+HALF_WIDTH
    avg = (antiderivative(hi)-antiderivative(lo))/(hi-lo)
    count = 1000
    h = (hi-lo)/count
    quadrature = sum(fraction(radius_from_x(lo+(i+.5)*h), K) for i in range(count))/count
    error_bound = K*K/sqrt(1.-K*K)*h*h/24
    assert abs(quadrature-avg) < error_bound + 1e-13
    return avg


def json_round(row):
    if isinstance(row, dict):
        return {k:json_round(item) for k,item in row.items()}
    if isinstance(row, list):
        return [json_round(item) for item in row]
    return round(row, 10)


def calculation():
    xlo, xhi = fraction(3., 1.), 1.
    inside_weight = (X_BAR-X_OUT)/(X_IN-X_OUT)
    witness = {"one_band": [(1., X_BAR)],
               "two_bands": [(inside_weight, X_IN), (1.-inside_weight, X_OUT)]}
    cert_mix = (X_BAR-xlo)/(xhi-xlo)
    lower = (1.-cert_mix)*small_aperture(xlo)+cert_mix*small_aperture(xhi)
    upper = small_aperture(X_BAR)

    def angular(y):
        return THETA*(CORE+y)/(K*(CORE+X_BAR))

    candidates = {}
    for name, bands in witness.items():
        first = sum(w*x for w,x in bands)
        second = sum(w*band(x) for w,x in bands)
        # All finite-width bands avoid the holdout dynamical node (1.2R).
        m_inner = CORE
        for w,x in bands:
            radial_lo,radial_hi = radius_from_x(x+HALF_WIDTH),radius_from_x(x-HALF_WIDTH)
            assert 1 < radial_lo < radial_hi < 3
            assert radial_hi < 1.2 or radial_lo > 1.2
            if radial_hi < 1.2:
                m_inner += w
        assert abs(first-X_BAR) < 1e-14 and lower < second < upper
        candidates[name] = {
            "shell_mass_fractions": [w for w,x in bands],
            "radial_bands_in_units_R": [[radius_from_x(x+HALF_WIDTH),radius_from_x(x-HALF_WIDTH)] for w,x in bands],
            "projected_shell_mass_at_R": first, "projected_shell_mass_at_kR": second,
            "reduced_deflection_at_kR_arcsec": angular(second),
            "signed_source_angle_if_image_at_kR_arcsec": K*THETA-angular(second),
            "enclosed_mass_at_1p2R": m_inner, "circular_speed_squared_at_1p2R_in_GMshell_over_R": m_inner/1.2
        }
    single, double = candidates.values()
    diff = single["reduced_deflection_at_kR_arcsec"]-double["reduced_deflection_at_kR_arcsec"]
    ratio = sqrt(double["enclosed_mass_at_1p2R"]/single["enclosed_mass_at_1p2R"])
    assert diff>0 and ratio>1
    return json_round({
        "angular_calibration_arcsec": THETA, "held_out_aperture_ratio": K,
        "dimensionless_setup": {"core_mass_relative_to_annulus":CORE,"registered_first_aperture_annular_mass":X_BAR,
                                  "support_R":[1.,3.],"uniform_in_x_halfwidth": HALF_WIDTH},
        "sharp_closed_bounds_annular_second_mass": [lower, upper],
        "sharp_closed_bounds_second_reduced_deflection_arcsec":[angular(lower),angular(upper)],
        "positive_finite_width_sources": candidates,
        "conditional_difference_arcsec": diff, "symmetric_absolute_angular_tolerance_for_disjoint_intervals_arcsec": diff/2,
        "speed_ratio_at_independent_node_1p2R": ratio,
        "no_first_aperture_sharp_bounds": [small_aperture(xlo),small_aperture(xhi)]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    path = HERE/"independent_results.json"
    result = (json.dumps(calculation(), indent=2)+"\n").encode("utf-8")
    if ap.parse_args().check:
        if path.read_bytes() != result:
            raise SystemExit("registered two-aperture result differs")
    else:
        path.write_bytes(result)
    print("2085 two-aperture check", hashlib.sha256(result).hexdigest()[:12])
