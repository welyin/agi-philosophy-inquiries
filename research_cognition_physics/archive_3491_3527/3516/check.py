"""Charged Dirac shape spectra, independently projected in fixed axial sectors."""
import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.polynomial import Legendre
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())
MODELS = ("fixed_two_form", "uniform_B", "fixed_two_form_curvature")
ETA = -math.sqrt(2)/8


@lru_cache(maxsize=None)
def basis(m, cutoff, order):
    x, weights = leggauss(order)
    h = np.sqrt(1-x*x)
    upper, derivative = [], []
    first = abs(m)
    for j in range(first, cutoff+1):
        poly = Legendre.basis(j).deriv(first)
        u = h**first*poly(x)
        du = -h**(first+1)*poly.deriv()(x)
        if first:
            du += first*x*h**(first-1)*poly(x)
        norm = math.sqrt(np.dot(weights, u*u))
        upper.append(u/norm)
        derivative.append((du-m*u/h)/norm)
    upper = np.column_stack(upper)
    derivative = np.column_stack(derivative)
    lower_start = max(first, 1)
    js = np.arange(lower_start, cutoff+1)
    energies = np.sqrt(js*(js+1))
    lower = derivative[:, lower_start-first:]/energies
    adjoint = upper[:, lower_start-first:]*energies
    assert np.max(abs(upper.T@(weights[:, None]*upper)-np.eye(upper.shape[1]))) < 2e-11
    assert np.max(abs(lower.T@(weights[:, None]*lower)-np.eye(lower.shape[1]))) < 2e-11
    return x, weights, upper, lower, derivative, adjoint


def levels(t, model, m, cutoff, quad, target_js, include_spinors=False):
    x, wt, upper, lower, derivative, adjoint = basis(m, cutoff, quad)
    sin_theta = np.sqrt(1-x*x)
    f = 1+t*(3*x*x-1)
    inv_sqrt = 1/np.sqrt(f)
    dlogb = 1.5*t*x*sin_theta/f
    connection = .5*t*x*sin_theta if model == "uniform_B" else 0.
    lap_sigma = 3*t*(1-3*x*x)/f-18*t*t*x*x*(1-x*x)/f**2
    curvature = 2*(1-lap_sigma)/f
    potential = ETA*curvature*(curvature-2)/2 if model == "fixed_two_form_curvature" else np.zeros_like(x)
    low_action = inv_sqrt[:,None]*(derivative+(dlogb+connection)[:,None]*upper)
    up_action = inv_sqrt[:,None]*(adjoint+(-dlogb+connection)[:,None]*lower)
    offdiag = lower.T@(wt[:,None]*low_action)
    assert np.max(abs(offdiag.T-upper.T@(wt[:,None]*up_action))) < 2e-10
    diagonal = wt*potential
    matrix = np.block([[upper.T@(diagonal[:,None]*upper), offdiag.T],
                       [offdiag, lower.T@(diagonal[:,None]*lower)]])
    eigenvalues, vectors = np.linalg.eigh(matrix)
    out = {}
    for j in target_js:
        # Rank counting at t=0. Small deformation is checked by spectral separations.
        idx = lower.shape[1]+j-abs(m)
        val = eigenvalues[idx]
        coeff = vectors[:,idx]
        a, b = coeff[:upper.shape[1]], coeff[upper.shape[1]:]
        r1 = up_action@b+(potential-val)*(upper@a)
        r2 = low_action@a+(potential-val)*(lower@b)
        residual = math.sqrt(np.dot(wt,r1*r1+r2*r2))
        gap = min(abs(np.delete(eigenvalues, idx)-val))
        assert gap > .7
        out[j] = (val, residual, upper@a, lower@b) if include_spinors else (val, residual)
    return out


def first_derivative(j, m, model):
    e = math.sqrt(j*(j+1))
    angular = (j*(j+1)-3*m*m)/((2*j-1)*(2*j+3))
    spin = angular*(1-1.5/e**2)
    shape = -e*spin
    if model == "uniform_B":
        shape -= angular/(2*e)
    if model == "fixed_two_form_curvature":
        shape += 8*ETA*spin
    return shape


def zero_cap(t, model):
    x, wt = leggauss(80)
    cap = CFG["north_cap_cos_theta"]
    def integrate(left, right):
        y = (right-left)*x/2+(right+left)/2
        density = np.sqrt(1+t*(3*y*y-1))
        if model == "uniform_B":
            density *= np.exp(t*y*y/2)
        return (right-left)*np.dot(wt, density)/2
    return integrate(cap,1)/integrate(-1,1)


def drive_strength(t, model, j, cutoff, quad):
    # Actual scalar potential x sin(theta) cos(phi), or sin(theta)^2 cos(2 phi).
    x, wt, *_ = basis(0, cutoff, quad)
    profiles = [levels(t,model,m,cutoff,quad,[j],True)[j] for m in (0,j)]
    _, _, u0, v0 = profiles[0]
    _, _, u1, v1 = profiles[1]
    envelope = x*np.sqrt(1-x*x) if j == 1 else 1-x*x
    element = np.dot(wt, (u0*u1+v0*v1)*envelope)/2
    return element**2


def analyze():
    results = {}
    step = CFG["slope_step"]
    cutoffs, quads = CFG["basis_cutoffs"], CFG["quadrature_orders"]
    for model in MODELS:
        slopes = {f"{j},{m}": first_derivative(j,m,model) for j,m in CFG["readouts"]}
        largest_diff = 0.
        for j, m in CFG["readouts"]:
            plus = levels(step,model,m,cutoffs[-1],quads[-1],[j])[j][0]
            minus = levels(-step,model,m,cutoffs[-1],quads[-1],[j])[j][0]
            largest_diff = max(largest_diff,abs((plus-minus)/(2*step)-slopes[f"{j},{m}"]))
        assert largest_diff < 1e-6
        rows = []
        for t in CFG["deformations"]:
            energies, residuals, changes = {}, [], []
            for m in (0,1,2):
                targets = [j for j, mm in CFG["readouts"] if mm == m]
                if m == 0:
                    targets.append(0)
                low, high = [levels(t,model,m,cut,nq,targets) for cut,nq in zip(cutoffs,quads)]
                for j in targets:
                    val, residual = high[j]
                    energies[f"{j},{m}"] = val
                    changes.append(abs(val-low[j][0]))
                    residuals.append(residual)
            # Reflection x -> -x pairs the two signs of the axial weight.
            minus_m = levels(t,model,-2,cutoffs[-1],quads[-1],[2])[2][0]
            assert abs(minus_m-energies["2,2"]) < 2e-11
            rows.append(dict(t=t, energies=energies, j1_splitting=energies["1,1"]-energies["1,0"],
                    j2_splitting=energies["2,2"]-energies["2,0"], largest_cutoff_change=max(changes),
                    largest_sampled_residual=max(residuals),
                    single_axial_branch_charge_drive_weight={str(j):drive_strength(t,model,j,cutoffs[-1],quads[-1]) for j in (1,2)},
                    minimal_zero_mode_north_cap_charge=(zero_cap(t,model) if model != "fixed_two_form_curvature" else None)))
        results[model] = dict(slopes=slopes,
            j1_splitting_slope=slopes["1,1"]-slopes["1,0"], j2_splitting_slope=slopes["2,2"]-slopes["2,0"],
            max_centered_slope_error=largest_diff, finite=rows)
    return results


def close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x,y) for x,y in zip(a,b))
    if a is None or b is None:
        return a is b
    return math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    out = analyze()
    path = HERE/"results.json"
    if args.check:
        assert close(out,json.loads(path.read_bytes())), "3516 results mismatch"
        print("3516 check passed")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
