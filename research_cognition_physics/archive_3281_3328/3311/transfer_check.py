"""Signed slow/null transfer with a common improvement, from two three-field states."""

import argparse
import importlib.util
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "transfer_inputs.json").read_text(encoding="utf-8"))


def forms(state):
    r, u, s, w = state
    f, sig = u/r, s/r
    def deriv(y):
        full = np.r_[(4*y[0]-y[1])/3, y, 0.]
        return np.gradient(full, r[0])[1:-1]
    G = deriv(f)**2 + .5*deriv(sig)**2
    V = f*f*(1-sig)**2 + .5*sig**2
    K = w*w*f*f
    rho, trace = K+G+V, 3*K-G-3*V
    measure = 4*math.pi*r[0]*r*r
    x, weights = leggauss(P["angular_quadrature_order"])
    rows = []
    for k in P["wavenumbers"]:
        raw = np.cos(k*r[:, None]*x)
        j0 = raw @ (weights/2)
        j2 = -raw @ (weights*(3*x*x-1)/4)
        F = (measure*j0)@rho
        U = k*k*(measure*j0)@(f*f)
        # Conservation eliminates the near cancellation of volume pressures at small k.
        tau = 4*(measure*j2)@G
        raw_trace = (measure*j0)@trace
        rows.append([F, tau, U, raw_trace])
    return np.array(rows)


def double_ratio(a, xi, t, u):
    b = (1-2*a)*xi
    slow = 1+a*t+b*u
    null = 1+.5*t
    return (slow[1]/slow[0])/(null[1]/null[0])


def calculate():
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("radial3308", HERE/P["radial_solver"])
    radial = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(radial)
    grids, convergence = [], []
    for n in P["charges"]:
        state = None
        seq = []
        for size in P["radial_steps"]:
            state = radial.solve(n, P["box_radius"], size, state)
            seq.append(forms(state))
        # The centered field equations and centered-gradient quadrature have O(h^2) error.
        prev, high = (4*seq[1]-seq[0])/3, (4*seq[2]-seq[1])/3
        assert np.max(np.abs((high-prev)/high[:, :1])) < 3e-6
        assert np.max(abs(high[:, 1]-high[:, 3])/high[:, 0]) < 3e-7
        convergence.append({"charge": n, "max_two_extrapolations_difference_over_F":
                            np.max(np.abs((high-prev)/high[:, :1])),
                            "max_pressure_integral_minus_shear_over_F":
                            np.max(abs(high[:, 1]-high[:, 3])/high[:, 0])})
        grids.append(high[:, :3])
    arr = np.array(grids)
    F, tau, U = np.moveaxis(arr, 2, 0)
    t, u = tau/F, U/F
    a, xi = P["synthetic_trace_weight_and_improvement"]
    D = double_ratio(a, xi, t, u)
    y = D*(1+t[1]/2)/(1+t[0]/2)
    matrix = np.stack([y*t[0]-t[1], y*u[0]-u[1]], axis=1)
    unnormalized = 1+a*t+(1-2*a)*xi*u
    # Logarithmic readout defines dimensionless, relative measurement perturbations.
    j_a = (t[1]-2*xi*u[1])/unnormalized[1] - (t[0]-2*xi*u[0])/unnormalized[0]
    j_xi = (1-2*a)*(u[1]/unnormalized[1]-u[0]/unnormalized[0])
    jac = np.stack([j_a, j_xi], axis=1)
    step = 1e-5
    for col, direction in enumerate(((step,0), (0,step))):
        da, dx = direction
        dplus = np.log(double_ratio(a+da, xi+dx, t, u))
        dminus = np.log(double_ratio(a-da, xi-dx, t, u))
        assert np.max(abs((dplus-dminus)/(2*step)-jac[:, col])) < 4e-11
    fits = []
    for use in list(itertools.combinations(range(len(y)), 2)) + [tuple(range(len(y)))]:
        indices = list(use)
        aa, bb = np.linalg.lstsq(matrix[indices], (1-y)[indices], rcond=None)[0]
        singular = np.linalg.svd(jac[indices], compute_uv=False)
        assert abs(aa-a) < 1e-8 and abs(bb/(1-2*aa)-xi) < 1e-8
        fits.append({"wavenumbers": [P["wavenumbers"][i] for i in use],
                     "a": aa, "xi": bb/(1-2*aa), "jacobian_singular_values": singular.tolist(),
                     "local_condition_number": singular[0]/singular[-1],
                     "worst_absolute_parameter_gain_per_log_data_norm": 1/singular[-1]})
    comp = P["competitor_trace_weight"]
    i = P["wavenumbers"].index(P["calibration_wavenumber"])
    xi2 = ((1-y[i])-matrix[i, 0]*comp)/(matrix[i, 1]*(1-2*comp))
    model = double_ratio(comp, xi2, t, u)
    assert abs(model[i]-D[i]) < 1e-13 and abs(model[-1]-D[-1]) > 1e-4
    for blind in P["blind_improvement_values"]:
        assert np.allclose(double_ratio(.5, blind, t, u), 1, atol=1e-14, rtol=0)
    return {"forms_Q_then_k_F_tau_U": arr.tolist(), "recovered_cases": fits, "grid_tests": convergence,
            "synthetic_slow_over_null_cross_ratio": D.tolist(), "log_ratio_jacobian": jac.tolist(),
            "single_k_fit_at_competing_a": {"a": comp, "xi": xi2, "predicted": model.tolist(),
                                             "signed_residual": (model-D).tolist()},
            "blind_a_one_half_cross_ratios": [1, 1, 1]}


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return 0. if abs(x) < 1e-13 else float(f"{x:.8g}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    result = rounded(calculate())
    output = HERE/"transfer_results.json"
    if args.check:
        def same(a,b):
            if isinstance(a, dict):
                return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
            if isinstance(a,list):
                return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
            return math.isclose(a,b,abs_tol=2e-9,rel_tol=2e-7)
        assert same(result, json.loads(output.read_text(encoding="utf-8")))
        print("3311 independent transfer checks passed")
    else:
        output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
