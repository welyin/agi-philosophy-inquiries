"""Finite tagged beam: equal areas from vacuum shear and positive Ricci curvature."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def simpson(function, end, n=4096):
    total = function(0) + function(end)
    return end * (total + sum((4 if j % 2 else 2) * function(end * j / n)
                              for j in range(1, n))) / (3 * n)


def curv(u):
    return (math.tan(u) + math.tanh(u)) ** 2 / 2


def expansion(u):
    return -math.tan(u) + math.tanh(u)


def checked_values(end):
    axes = [math.cos(end), math.cosh(end)]
    area = math.prod(axes)
    radius = math.sqrt(area)
    theta = expansion(end)
    geometric_source = simpson(curv, end)
    expansion_cost = simpson(lambda t: expansion(t) ** 2 / 2, end)
    assert abs(geometric_source + expansion_cost + theta) < 1e-11
    area_only = -theta - 2 * math.log(radius) ** 2 / end
    shape_aware = -theta - sum(math.log(a) ** 2 for a in axes) / end
    assert shape_aware >= 0 and 0 <= geometric_source <= area_only
    assert abs(area_only - shape_aware - math.log(axes[1] / axes[0]) ** 2 / (2 * end)) < 1e-13
    # Separate finite-difference geometry calculation: u''/u is the isotropic curvature.
    step = 1e-4
    def radius_at(t):
        return math.sqrt(math.cos(t) * math.cosh(t))
    d2 = (radius_at(end + step) - 2 * radius + radius_at(end - step)) / step ** 2
    assert abs(-2 * d2 / radius - curv(end)) < 2e-6
    return {
        "affine_endpoint_omega_L": end, "same_area": round(area, 12),
        "vacuum_principal_stretches": [round(a, 12) for a in axes],
        "positive_Ricci_two_equal_stretches": [round(radius, 12)] * 2,
        "same_final_expansion_over_omega": round(theta, 12),
        "final_positive_Rkk_over_omega_squared": round(curv(end), 12),
        "integral_positive_Rkk_over_omega": round(geometric_source, 12),
        "integral_vacuum_Rkk_over_omega": 0,
        "area_only_integral_upper_over_omega": round(area_only, 12),
        "vacuum_tagged_screen_integral_upper_over_omega": round(shape_aware, 12),
    }


def rotating_markers(end):
    b = math.log(2) / 2
    def q(u):
        return math.tan(u * u / 2) + u * u
    def angle(u):
        return simpson(lambda s: math.sqrt(q(s)) / math.sinh(2 * b), u, n=256)
    def gram(u):
        phi = angle(u)
        c, s = math.cos(phi), math.sin(phi)
        return (2 * c * c + 0.5 * s * s, 1.5 * c * s, 2 * s * s + 0.5 * c * c)
    step = 1e-5
    xx, xy, yy = gram(end)
    dx, dy, dz = [(r-l)/(2 * step) for l,r in zip(gram(end-step), gram(end+step))]
    assert abs(xx * yy - xy * xy - 1) < 1e-13
    gx, gy, gz, gw = yy*dx - xy*dy, yy*dy - xy*dz, xx*dy - xy*dx, xx*dz - xy*dy
    shear_cost = (gx*gx + 2*gy*gz + gw*gw) / 4
    assert abs(shear_cost - 2*q(end)) < 1e-8
    radius = math.cos(end * end / 2)
    return {
        "same_principal_lengths_rotating_and_fixed": [round(radius * math.sqrt(2), 12),
                                                     round(radius / math.sqrt(2), 12)],
        "fixed_and_rotating_normalized_Gram_xy": [0, round(xy, 12)],
        "fixed_and_rotating_integrated_Rkk": [round(2 * simpson(q, end), 12), 0],
        "fixed_and_rotating_normalized_squared_diagonal_marker_length":
            [2.5, round(xx + 2*xy + yy, 12)],
    }


def run():
    rows = [checked_values(t) for t in (0.2, 0.5, 0.8)]
    # Saturation of the stretch-cost bound for a constant symmetric optical deformation.
    for rates in [(-0.23, 0.48), (0.0, 0.32), (-0.51, -0.31)]:
        length = 0.8
        logs = [math.log(math.exp(length * b)) for b in rates]
        assert abs(sum(x * x for x in logs) / length - length * sum(b*b for b in rates)) < 1e-14
    return {"scope": "dimensionless exact caustic-free tagged beams; geometry only",
            "common_initial_J_Jprime": ["identity", "zero"], "checks": rows,
            "additional_noncommuting_example_separate_elliptical_launch": rotating_markers(0.8)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = Path(__file__).with_name("independent_results.json")
    data = (json.dumps(run(), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if args.check:
        if data != target.read_bytes():
            raise SystemExit("2424 independent results differ")
    else:
        with target.open("xb") as result:
            result.write(data)
    print("2424 independent", hashlib.sha256(data).hexdigest()[:12])
