from pathlib import Path
import argparse
import json
import math
import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent
I = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf8"))


def quadrature(n, low, high):
    x, w = leggauss(n)
    return (high + low + (high - low) * x) / 2, w * (high - low) / 2


def slab_response(n, thickness, density):
    geo = I["geometry_m"]
    length, gap = geo["beam"], geo["face_gap"]
    a, b = geo["slab_length"] / 2, geo["slab_width"] / 2
    x, w = quadrature(n, -length / 2, length / 2)
    beta = I["free_free_beta"]
    ratio = (math.cosh(beta) - math.cos(beta)) / (math.sinh(beta) - math.sin(beta))

    def mode(s):
        return np.cosh(s) + np.cos(s) - ratio * (np.sinh(s) + np.sin(s))

    u = mode(beta * (x / length + .5)) / mode(beta / 2)
    norm = w @ (u * u)

    def omega(y, at):
        return sum(2 * np.arctan2(h * b, y * np.sqrt(h*h + b*b + y*y))
                   for h in (a - at, a + at))

    def project(s):
        return I["G"] * density * (w * u) @ s / norm

    gradient = project(omega(gap + thickness, x) - omega(gap, x))
    y, wy = quadrature(n, gap, gap + thickness)

    def projected_field(shift):
        return project(omega(y[:, None] + shift, x).T @ wy)

    def derivative(step):
        return (projected_field(step) - projected_field(-step)) / (2 * step)

    omega_d = 2 * math.pi * I["f_design_Hz"]
    gain = abs(gradient) * I["Q_design"] / omega_d
    amp_step = .01 * I["v_center_design_m_s"] / gain
    phase_step = math.sin(math.radians(.5)) * I["v_center_design_m_s"] / gain
    rods = I["ordinary_rod_example"]
    free_step = (2 * I["G"] * rods["rod_count"] * rods["each_kg"]
                 / rods["minimum_separation_m"]**2 / omega_d**2)
    assert abs(derivative(1e-5)/gradient - 1) < 2e-7
    assert abs(w @ u) < 1e-12 and abs(amp_step) < gap / 10
    return {key:float(value) for key,value in {
        "slab_mass_kg": 4*a*b*thickness*density,
        "mode_average_m":w @ u,"mode_squared_norm_m":norm,
        "point_center_gradient_per_s2": I["G"] * density * (omega(gap+thickness,0)-omega(gap,0)),
        "modal_gradient_per_s2": gradient, "center_velocity_gain_per_s":gain,
        "displacement_for_1pct_m":amp_step,"displacement_for_half_degree_quadrature_m":phase_step,
        "implied_shield_accel_for_1pct_m_s2":amp_step*omega_d**2,
        "finite_secant_over_derivative_at_1pct":derivative(amp_step)/gradient,
        "free_rod_driven_harmonic_displacement_bound_m":free_step,
        "one_percent_displacement_over_free_bound":amp_step/free_step}.items()}


def compute():
    out = {}
    for label,t,rho in I["slabs"]:
        fine = slab_response(64,t,rho)
        coarse = slab_response(40,t,rho)
        assert abs(fine["modal_gradient_per_s2"] / coarse["modal_gradient_per_s2"] - 1) < 1e-10
        out[label] = {k:float(f"{v:.8g}") if k!="mode_average_m" else round(v,12)
                      for k,v in fine.items()}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute()
    path = HERE / "independent_results.json"
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf8"))
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result))
