"""Move the physical charge centers while preserving every zero-field band energy."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "independent_inputs.json").read_bytes())


def moments(mu, n):
    # (1-cos k) replaced by the cancellation-free 2 sin^2(k/2).
    k = (np.arange(n) + .5) * 2 * np.pi / n - np.pi
    # Even integrands: each positive half-grid point represents a reflected pair.
    sy = np.sin(k[n//2:] / 2)**2
    yz = sy[:, None] + sy[None, :]
    accum = np.zeros(3)
    for sx in sy:
        e2 = mu*mu + 4*(sx + yz)
        weight = 1 / (e2*np.sqrt(e2))
        total = weight.mean()
        accum += [total, sx*total, sx*(sy[:, None]*weight).mean()]
    return accum / len(sy)


def coefficients(m, s):
    a, b, d = m
    eps = 2*a/3 + (s - 1/3)*b
    net = (s - 1/3)*b + ((s - 1)**2 - 4/3)*d
    return np.array([eps, eps + net])


def zero(m):
    a, b = 0., 1.
    for _ in range(55):
        center = (a+b)/2
        ep, mag = coefficients(m, center)
        if mag > ep:
            b = center
        else:
            a = center
    return (a+b)/2


def finite_q(mu, s, q, n=96):
    # Independent finite-momentum transverse current trace in the physical-position Bloch basis.
    k = (np.arange(n) + .5) * 2 * np.pi / n - np.pi
    sy = np.sin(k[:, None]/2)**2
    yz = sy + sy.T
    jy2 = (1-sy) + s*sy
    ly2 = np.sin(k[:, None])**2
    total = []
    for x in k:
        e2 = mu*mu + 4*(np.sin(x/2)**2 + yz)
        e = np.sqrt(e2)
        ep = np.sqrt(mu*mu + 4*(np.sin((x+q/2)/2)**2 + yz))
        em = np.sqrt(mu*mu + 4*(np.sin((x-q/2)/2)**2 + yz))
        cross = mu*mu + 4*yz + 4*(np.sin(x/2)**2-np.sin(q/4)**2)*np.cos(math.sqrt(s)*q/2)
        response = 4*(jy2*(1+cross/(ep*em))-2*ly2/(ep*em))/(ep+em)
        base = 4*(jy2-ly2/e2)/e
        total.append(np.mean((base-response)/q**2))
    return float(np.mean(total))


def analyze():
    rows = []
    for j in CFG["hoppings"]:
        each = [moments(m/j, CFG["largest_order"]) for m in CFG["masses"]]
        total = np.sum(each, axis=0)
        per = [zero(m) for m in each]
        root = zero(total)
        ends = [coefficients(total,s) for s in CFG["geometry_readouts"]]
        # The contour error of the integral in each of three independent axes separately.
        mu = min(CFG["masses"])/j
        rho = .8*mu
        real_floor = mu**2-2*(math.cosh(rho)-1)
        strip_bound = ((1+math.cosh(rho))/2)**2 / real_floor**1.5
        alias_per_moment = 6*strip_bound/math.expm1(CFG["largest_order"]*rho)
        check_m = CFG["masses"][-1]/j
        target = coefficients(each[-1], root)[1]
        qvals = [finite_q(check_m,root,q,128) for q in CFG["test_q"]]
        extrap = (4*qvals[-1]-qvals[-2])/3
        assert abs(extrap-target) < 3e-5
        rows.append({"J":j,"per_flavor_moments":np.asarray(each).tolist(),
                     "per_flavor_lambda":np.sqrt(per).tolist(),"three_species_lambda":math.sqrt(root),
                     "endpoint_speeds_over_J":[float(math.sqrt(mag/ep)) for ep,mag in ends],
                     "per_flavor_quadrature_alias_upper":alias_per_moment,
                     "finite_q_heavy_at_joint_geometry":qvals,"zero_q_integrated":float(target),
                     "extrapolated_from_finite_q":extrap})
    for row,other in zip(rows, reversed(rows)):
        frozen = other["three_species_lambda"]**2
        m = np.sum(row["per_flavor_moments"],axis=0)
        eps,mag=coefficients(m, frozen)
        row["speed_over_J_using_other_registered_geometry"]=math.sqrt(mag/eps)
    return rows


def close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=1e-7, abs_tol=2e-10)


if __name__ == "__main__":
    parse = argparse.ArgumentParser()
    parse.add_argument("--check", action="store_true")
    args = parse.parse_args()
    calculated = analyze()
    out = HERE / "independent_results.json"
    if args.check:
        assert close(calculated,json.loads(out.read_bytes()))
        print("3510 actual charge embedding, transverse traces and held hopping checked")
    else:
        out.write_text(json.dumps(calculated, indent=2) + "\n", encoding="utf8")
