"""Round 2958: IBP form of the chiral charge and finite-window error certificate."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
L, BETA, C = 4.0, 3.0, 1.0
A = math.pi / BETA
J = math.pi * C / (12 * BETA**2)
GAMMA = C / (24 * math.pi)


def charges(eps, order=80):
    y, weights = np.polynomial.legendre.leggauss(order)
    jacy = 2 / L
    u = (1 + y) / jacy
    z = 1 - y**2
    # Closed-form logarithmic ray velocity and its first derivative.
    q_minus_one = -16 * eps * y * z**3
    q_prime = -32 * eps / L * z**2 * (1 - 7 * y**2)
    v = np.log1p(q_minus_one)
    dv = q_prime / (1 + q_minus_one)

    sh = math.sinh(A * L)
    w = BETA * (math.cosh(A * L) - np.cosh(A * L * y)) / sh
    dw = -2 * math.pi * np.sinh(A * L * y) / sh
    ddw = -4 * math.pi * A * np.cosh(A * L * y) / sh
    odd = y * z
    dodd = (1 - 3 * y**2) * jacy
    ddodd = -6 * y * jacy**2
    alt = w * (1 + odd)
    ddalt = ddw * (1 + odd) + 2 * dw * dodd + w * ddodd

    def evaluate(weight, curvature):
        # Schwarzian = v'' - v'^2/2. At both ends v=0 and weight=0.
        density = weight * (J * np.expm1(2 * v) + GAMMA * dv**2 / 2) - GAMMA * curvature * v
        return float(weights @ density / jacy)

    return evaluate(w, ddw), evaluate(alt, ddalt)


def error_budget(eps):
    # y=2u/L-1. All global extrema come from endpoints and stationary points.
    a = abs(eps)
    delta = 16 * a / math.sqrt(7) * (6 / 7)**3
    max_qp = 32 * a / L
    critical = [(180+s*math.sqrt(180**2-4*210*18))/(420) for s in [-1, 1]]
    shape = max(abs(math.sqrt(t)*(-18+60*t-42*t*t)) for t in critical + [0, 1])
    max_qpp = 64 * a / L**2 * shape
    # On t in [0,1], -18+180t-210t² has max absolute value 48.
    max_qppp = 128 * a / L**3 * 48
    lo = 1-delta
    peak = J * (2*delta+delta**2) + GAMMA*(max_qpp/lo + 1.5*(max_qp/lo)**2)
    peak_slope = 2*J*(1+delta)*max_qp + GAMMA*(
        max_qppp/lo + 4*max_qp*max_qpp/lo**2 + 3*(max_qp/lo)**3)
    wmax = BETA * (1+2/(3*math.sqrt(3)))
    wslope = 2*math.pi*(1+2/(3*math.sqrt(3))) + 4*BETA/L
    # Separate deterministic numerical quadrature from 4096 physical window energies.
    quadrature = L**2 * (peak*wslope + peak_slope*wmax) / (4*131072)
    physical = wslope*(L/4096)*L*peak + wmax*.00012+.00045
    true_weight_max = BETA * math.tanh(A * L / 2)
    physical_true = 2*math.pi*(L/4096)*L*peak + true_weight_max*.00012+.00045
    return {
        "positive_ray_velocity_lower": lo, "abs_reference_subtracted_flux_upper": peak,
        "abs_flux_derivative_upper": peak_slope,
        "model_quadrature_bound_nats": quadrature+2e-12,
        "physical_windows_and_reference_total_bound_nats": physical,
        "true_weight_physical_windows_and_reference_bound_nats": physical_true,
    }


def raw_midpoint(eps):
    n = 131072
    y = ((np.arange(n) + .5)/n)*2-1
    z = 1-y**2
    q = 1-16*eps*y*z**3
    qp = -32*eps/L*z**2*(1-7*y**2)
    qpp = -64*eps/L**2*y*z*(-18+42*y**2)
    flux = J*(q**2-1)-GAMMA*(qpp/q - 1.5*(qp/q)**2)
    w = BETA*(math.cosh(A*L)-np.cosh(A*L*y))/math.sinh(A*L)
    return [float(L*np.mean(w*flux)), float(L*np.mean(w*(1+y*z)*flux))]


def compute():
    rows = []
    for eps in [-.02, .02]:
        true, alternative = charges(eps)
        mid = raw_midpoint(eps)
        bounds = error_budget(eps)
        assert max(abs(mid[0]-true),abs(mid[1]-alternative)) < 1e-10
        assert mid[0] - bounds["model_quadrature_bound_nats"] > 0
        qerr = bounds["model_quadrature_bound_nats"]
        assert mid[0] - qerr - bounds["true_weight_physical_windows_and_reference_bound_nats"] > 0
        if eps > 0:
            assert mid[1]+qerr+bounds["physical_windows_and_reference_total_bound_nats"] < -.008
        rows.append({"epsilon":eps,"D_true_nats":true,"D_alternative_nats":alternative,
                     "midpoint_crosscheck":mid,**bounds})
    assert abs(rows[0]["D_true_nats"]-rows[1]["D_true_nats"]) < 1e-11
    slope = (charges(1e-6)[1]-charges(-1e-6)[1])/(2e-6)
    return {"rows":rows, "alternative_first_variation_per_epsilon":slope,
            "true_first_variation_per_epsilon":0.0}


def compare(reference, result):
    if isinstance(reference, dict):
        assert reference.keys()==result.keys()
        for key in reference:
            compare(reference[key],result[key])
    elif isinstance(reference,list):
        assert len(reference)==len(result)
        for a,b in zip(reference,result):
            compare(a,b)
    else:
        assert math.isclose(reference,result,abs_tol=2e-11,rel_tol=2e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=ROOT/"independent_results.json"
    current=compute()
    if args.check:
        compare(json.loads(path.read_text(encoding="utf-8")),current)
        print("2958 independent OK")
    else:
        path.write_text(json.dumps(current,indent=2)+"\n",encoding="utf-8")
