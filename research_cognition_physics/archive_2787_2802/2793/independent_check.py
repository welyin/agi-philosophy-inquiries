"""Check equal-time spinor normalization, both contour signs, and the six-window certificate."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np


def beta_integral(n):
    value = Fraction(2)
    for j in range(1, n+1):
        value *= Fraction(2*j, 2*j+1)
    return value


def normalized_fourier(x):
    # Fourier transform of the polynomial bump divided by its zero mode.
    small = abs(x) < 16
    result = np.empty_like(x)
    arg = x[small]
    term = np.ones_like(arg)
    series = term.copy()
    for k in range(1, 55):
        term *= -arg**2/(2*k*(21+2*k))
        series += term
    result[small] = series
    arg = x[~small]
    jprev = np.sin(arg)/arg
    jnext = (jprev-np.cos(arg))/arg
    for k in range(2, 11):
        jprev, jnext = jnext, (2*k-1)*jnext/arg-jprev
    result[~small] = math.prod(range(1, 22, 2))*jnext/arg**10
    return result


def spin_error():
    eye = np.eye(4)
    beta = np.diag([1, 1, -1, -1])
    zero = np.zeros((2, 2))
    ax, ay, az = [np.block([[zero, np.array(pauli)], [np.array(pauli), zero]]) for pauli in (
        [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
    chi = np.array([1, 0, 1, 0])/math.sqrt(2)
    residual = 0
    for x, y, rap in [(.8, -.6, 1.7), (-.2, .4, -1.2)]:
        b = math.sqrt(1+x*x+y*y)
        hz = beta+x*ax+y*ay
        e = b*math.cosh(rap)
        for sign in (-1, 1):
            proj = (eye + sign*(hz + b*math.sinh(rap)*az)/e)/2
            rest = (eye + sign*hz/b)/2
            undo = math.cosh(rap/2)*eye-sign*math.sinh(rap/2)*az
            lhs = e/math.sqrt(b)*undo@proj@chi
            rhs = math.sqrt(b)*np.exp(sign*rap/2)*rest@chi
            residual = max(residual, np.linalg.norm(lhs-rhs), abs(np.vdot(lhs, lhs)-e*np.vdot(proj@chi, proj@chi)))
    return float(residual)


def contour_error():
    zc, w, b = .25, .0625, 1.21
    y = np.linspace(-9, 9, 32769)
    py = b*np.sinh(y)
    spectral = normalized_fourier(w*py)*np.exp(-1j*zc*py)
    u, weights = np.polynomial.legendre.leggauss(200)
    z, zw = np.polynomial.legendre.leggauss(64)
    u *= 8
    weights *= 8
    factors = np.exp(-b*np.outer(np.cosh(u), zc+w*z)) @ (zw*(1-z*z)**10)
    factors /= float(beta_integral(10))
    error = 0
    for sign in (-1, 1):
        for k in (-.23, .17):
            integrand = spectral*np.exp((sign/2-1j*k)*y)
            real_line = (integrand.sum()-(integrand[0]+integrand[-1])/2)*(y[1]-y[0])
            shifted = np.exp(-np.pi*k/2-1j*sign*np.pi/4)*(weights @ (factors*np.exp((sign/2-1j*k)*u)))
            error = max(error, abs(real_line-shifted))
    return float(error)


def run():
    here = Path(__file__).resolve().parent
    config = json.loads((here/"inputs.json").read_text(encoding="utf-8"))
    earlier = json.loads((here/config["previous_run"]).read_text(encoding="utf-8"))
    spin, contour = spin_error(), contour_error()
    assert spin < 1e-12 and contour < 2e-8
    r = beta_integral(10)**2 / beta_integral(20)
    density = Fraction(2, 7)*Fraction(3, 10)**4*Fraction(1, 10)**2*r**3/(16*28)
    const = 3*density**2/280
    t = config["spectral_ratio_witness_T"]
    a = float(Fraction(23, 24)**4*const)*t
    bandwidth = config["ratio_outer_radius"]
    lam = config["coupling_for_ideal_ratio"]
    s = abs(lam)*t/2
    remainder = math.exp(s)*s**3/6
    rho = (2*s*remainder+remainder**2+config["required_absolute_device_error_per_outcome"])/(a*lam**2)
    tail = 16/(bandwidth**4*t**2*a)
    rows = []
    for factor in earlier["acceleration_factors"]:
        kappa = 2*math.pi*factor/(math.log(2)/2)
        for gap in earlier["gaps"]:
            overlap = .5-(gap+1)/kappa
            assert overlap >= .15 and kappa < 28
            error = 2*math.pi*bandwidth/kappa + math.log1p(tail) + math.log1p(2*rho/(1-rho))
            assert error < math.log(1.05)
            rows.append([gap, round(kappa, 8), float(const/t), round(error, 9), round(2*t*kappa, 2)])
    return {"spin_identity_error_below_1e-12": True, "two_contour_signs_error_below_2e-8": True,
            "window_columns": ["physical_gap", "rapidity_rate", "core_mass_lower", "log_ratio_error_upper", "single_leg_log_mass"],
            "windows": rows, "finite_probability_lower": float(f"{(1-rho)*a*lam**2:.12g}")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    path = Path(__file__).with_name("independent_results.json")
    if args.write:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    if args.check and json.loads(path.read_text(encoding="utf-8")) != result:
        raise SystemExit("independent spectral table differs")
    print(json.dumps(result, indent=2))
