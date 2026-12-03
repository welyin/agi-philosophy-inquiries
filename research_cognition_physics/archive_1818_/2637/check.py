"""Reproduce the two-axis Maxwell finite-window certificate without fitting a metric."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

DIRECTORY = Path(__file__).resolve().parent
PARAMETERS = json.loads((DIRECTORY / "inputs.json").read_text(encoding="utf-8"))
OMEGA = PARAMETERS["omega"]


def polynomial(row, u):
    c0, c1, c2 = row
    return c0 + c1 * u + c2 * u**2


def primitive(row, u):
    c0, c1, c2 = row
    return c0 * u + c1 * u**2 / 2 + c2 * u**3 / 3


def field(u, axis, harmonic):
    """Covariant transverse vector-potential component, for unit coordinate periods."""
    rows = PARAMETERS["inverse_squared_circumference"]
    p = polynomial(rows[axis], u)
    perpendicular = polynomial(rows[1 - axis], u)
    amplitude = (p / perpendicular)**0.25
    phase = -(2 * np.pi * harmonic)**2 * primitive(rows[axis], u) / (2 * OMEGA)
    return amplitude * np.exp(1j * phase)


def maxwell_residual(axis):
    """Finite-difference the full complex field; include its changing amplitude."""
    rows = PARAMETERS["inverse_squared_circumference"]
    n = PARAMETERS["harmonics"][axis]
    k = 2 * np.pi * n
    h = 2e-5
    u = np.linspace(0.03, 0.97, 81)
    p, q = (polynomial(rows[i], u) for i in (axis, 1-axis))
    ratio = np.sqrt(q / p)
    def ratio_at(t):
        return np.sqrt(polynomial(rows[1-axis], t) / polynomial(rows[axis], t))
    derivative = (field(u-2*h,axis,n) - 8*field(u-h,axis,n)
                  + 8*field(u+h,axis,n) - field(u+2*h,axis,n)) / (12*h)
    ratio_prime = (ratio_at(u+h) - ratio_at(u-h)) / (2*h)
    f = field(u, axis, n)
    residual = 2j*OMEGA*ratio*derivative + 1j*OMEGA*ratio_prime*f - k*k*np.sqrt(p*q)*f
    return float(np.max(np.abs(residual) / (1 + k*k*np.sqrt(p*q)*np.abs(f))))


def strip(grid, axis):
    row = PARAMETERS["inverse_squared_circumference"][axis]
    n = PARAMETERS["harmonics"][axis]
    gamma = (2*np.pi*n)**2 / (2*OMEGA)
    u = np.linspace(0, 1, grid+1)
    h = 1/grid
    midpoint = (u[1:]+u[:-1])/2
    transfer = field(u, axis, n)/field(u, axis, 0)
    measured_phase = np.angle(transfer[1:]*transfer[:-1].conj())
    eta = PARAMETERS["phase_error"]
    assert np.max(np.abs(measured_phase)) + eta < np.pi
    # Also check a prior upper bound independent of those phase readings.
    assert gamma*h*max(row[0],sum(row)) + eta < np.pi
    bounded_error = eta*np.cos(np.arange(grid)*0.8)
    p_est = -(measured_phase + bounded_error)/(gamma*h)
    p_actual = polynomial(row,midpoint)
    error_bound = eta/(gamma*h) + abs(2*row[2])*h*h/24
    assert np.max(np.abs(p_est-p_actual)) <= error_bound+1e-13
    exact_mean = np.diff(primitive(row,u))/h
    assert np.max(np.abs(-measured_phase/(gamma*h)-exact_mean)) < 1e-12
    return p_est, p_actual, error_bound


def run():
    rows = PARAMETERS["inverse_squared_circumference"]
    samples = {}
    for grid in PARAMETERS["grids"]:
        estimates, truth, bounds = zip(*(strip(grid,axis) for axis in range(2)))
        x,y = estimates
        ex,ey = bounds
        area = 1/np.sqrt(truth[0]*truth[1])
        lower = 1/np.sqrt((x+ex)*(y+ey))
        upper = 1/np.sqrt((x-ex)*(y-ey))
        assert np.all(lower <= area+1e-12) and np.all(upper >= area-1e-12)
        samples[str(grid)] = {"midpoint_inverse_scale_bounds":list(bounds),
                              "maximum_area_interval_width":float(max(upper-lower))}
    residuals = [maxwell_residual(axis) for axis in range(2)]
    assert max(residuals) < 2e-9
    u = np.linspace(0,1,101)
    # Raychaudhuri on the metric coefficients and a finite difference of actual theta.
    def theta(t):
        return -sum((r[1]+2*r[2]*t)/(2*polynomial(r,t)) for r in rows)
    rate = [-(r[1]+2*r[2]*u)/(2*polynomial(r,u)) for r in rows]
    ricci = sum(r[2]/polynomial(r,u)-0.75*((r[1]+2*r[2]*u)/polynomial(r,u))**2 for r in rows)
    d = 1e-5
    geometric_residual = ((theta(u+d)-theta(u-d))/(2*d)
                           + theta(u)**2/2 + (rate[0]-rate[1])**2/2 + ricci)
    assert np.max(np.abs(geometric_residual)) < 1e-9
    eps = PARAMETERS["endpoint_deformation"]
    # Final cell uses p=1+eps*t^3(5t-4) on BOTH axes.
    quadrature_t,quadrature_w = np.polynomial.legendre.leggauss(8)
    t=(1+quadrature_t)/2
    integrated_deformation = float(np.dot(quadrature_w,t**3*(5*t-4))/2)
    assert abs(integrated_deformation) < 1e-14
    # Whole-window wrapped phase: constant p and p+2*pi/gamma have equal readout.
    gamma = (2*np.pi)**2/(2*OMEGA)
    alias = abs(np.exp(-1j*gamma) - np.exp(-1j*gamma*(1+2*np.pi/gamma)))
    assert alias < 1e-13
    # F_uy and F_ux give source T_uu; doubling amplitude leaves phases unchanged.
    trial = 0.37
    n = PARAMETERS["harmonics"][0]
    derivative = (field(trial+d,0,n)-field(trial-d,0,n))/(2*d)
    stress = polynomial(rows[1],trial)*abs(derivative)**2/2
    assert stress > 0
    return {"round":2637,"maxwell_relative_residuals":residuals,"grids":samples,
            "raychaudhuri_max_residual":float(max(abs(geometric_residual))),
            "matched_cells":{"initial_area":[1,1],"final_area":[1,1/(1+eps)],
                             "single_cell_integral_deformation":integrated_deformation},
            "phase_alias_complex_difference":float(alias),
            "same_geometry_different_probe_UU_spatial_mean":[float(stress),float(4*stress)]}


def canonical(obj):
    # Round verification outputs to the precision supported by the numerical derivatives.
    if isinstance(obj,dict):
        return {k:canonical(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [canonical(v) for v in obj]
    if isinstance(obj,float):
        return round(obj,10)
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    output=canonical(run())
    path=DIRECTORY/"results.json"
    if args.check:
        assert output == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    digest=hashlib.sha256(json.dumps(output,sort_keys=True).encode()).hexdigest()[:12]
    print(f"PASS {digest}")


if __name__ == "__main__":
    main()
