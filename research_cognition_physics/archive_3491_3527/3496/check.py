"""Half-filled Wilson sea, independent electric and magnetic response. J=a=1."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def fields(kx, ky, kz, mass):
    sx, sy, sz = np.sin(kx), np.sin(ky), np.sin(kz)
    cx, cy, cz = np.cos(kx), np.cos(ky), np.cos(kz)
    w = mass + 3 - cx - cy - cz
    e = np.sqrt(sx*sx + sy*sy + sz*sz + w*w)
    return sx, sy, sz, cx, cy, w, e


def soft(kx, ky, kz, mass):
    """Taylor coefficients in t=q/2. M is a quadratic in port overlap."""
    sx, sy, sz, cx, cy, w, e = fields(kx, ky, kz, mass)
    dv = sy * (cy + w)
    e1 = sx * (cx + w) / e
    dd2 = -sx*sx + w*cx
    e2 = (1 + dd2 - e1*e1) / e
    p2 = e*e2 - e1*e1
    t0 = 2 * (1 - (dv/e)**2)
    vprod2 = dv * cx * sy - (sx*sy)**2
    t2 = ((dd2 - 1 - p2)
          - 2 * (vprod2 - (dv/e)**2 * p2)) / e**2
    det = cx*(sy*sy - w*cy) + sx*sx*cy
    a0 = cx*cy
    m0 = (t0*e2/(2*e**2) - t2/e) / 4
    m1 = -a0*det / e**3
    m2 = -(a0*sz)**2 / (2*e**3)
    epsilon = t0/(4*e**3)
    contact = 2*(sy*sy - w*cy)/e
    return epsilon, m0, m1, m2, contact - t0/e


def finite(kx, ky, kz, mass, q):
    """Contact and three coefficients of the positive interband subtraction."""
    t = q/2
    x1, sy, sz, _, cy, w1, e1 = fields(kx+t, ky, kz, mass)
    x2, _, _, _, _, w2, e2 = fields(kx-t, ky, kz, mass)
    _, _, _, _, _, w, e = fields(kx, ky, kz, mass)
    product = e1*e2
    dot = x1*x2 + sy*sy + sz*sz + w1*w2
    vprod = sy**2*(cy+w1)*(cy+w2)
    det = x1*(sy**2 - w2*cy) - x2*(sy**2 - w1*cy)
    # Rows (d+,d-,v), components x,y,Wilson.
    a = np.cos(kx)*cy*math.sin(t)
    gap_factor = 2/(e1+e2)
    sub0 = gap_factor*(1 + (dot-2*vprod)/product)
    sub1 = gap_factor*2*a*det/product
    sub2 = gap_factor*a*a*(1 - (dot-2*sz**2)/product)
    contact = 2*(sy*sy-w*cy)/e
    return contact, sub0, sub1, sub2


def bulk(order, mass, qs):
    # Each function is even in the real center coordinate of each axis.
    points = (np.arange(order//2) + 0.5)*2*np.pi/order
    y, z = points[:, None], points[None, :]
    totals = np.zeros(5)
    stripes = np.zeros((len(qs), 3))
    for x in points:
        totals += [np.mean(value) for value in soft(x, y, z, mass)]
        for i, q in enumerate(qs):
            contact, s0, s1, s2 = finite(x, y, z, mass, q)
            norm = 4*math.sin(q/2)**2
            stripes[i] += [np.mean(contact-s0)/norm,
                           -np.mean(s1)/norm, -np.mean(s2)/norm]
    return totals/len(points), stripes/len(points)


def site_operators():
    identity = np.eye(2)
    sx = np.array([[0, 1], [1, 0]])
    sy = np.array([[0, -1j], [1j, 0]])
    sz = np.diag([1., -1.])
    return ([np.kron(sx, p) for p in (sx, sy, sz)],
            np.kron(sz, identity), np.kron(sz, 1j*sz))


def box_energy(box, mass, amplitude, overlap):
    nx, ny, nz = box
    alpha, beta, extra = site_operators()
    eye = np.eye(nx)
    translation = np.roll(eye, -1, axis=0)  # plane wave e^(ikx) maps to e^(ik)
    px = (translation - translation.T)/(2j)
    cx = (translation + translation.T)/2
    phase = amplitude*np.cos(2*np.pi*np.arange(nx)/nx)
    energy = 0.
    for ky in 2*np.pi*np.arange(ny)/ny:
        py = np.diag(np.sin(ky+phase))
        cy = np.diag(np.cos(ky+phase))
        for kz in 2*np.pi*np.arange(nz)/nz:
            mass_block = (mass + 3 - math.cos(kz))*eye - cx - cy
            h = (np.kron(px, alpha[0]) + np.kron(py, alpha[1])
                 + np.kron(math.sin(kz)*eye, alpha[2]) + np.kron(mass_block, beta)
                 + overlap/2 * np.kron(px@py - py@px, extra))
            eig = np.linalg.eigvalsh(h)
            assert eig[2*nx-1] < 0 < eig[2*nx]
            energy += np.sum(eig[:2*nx])
    return energy / math.prod(box)


def raw_box_response(box, mass, overlap):
    nx, ny, nz = box
    q = 2*np.pi/nx
    x, y, z = np.meshgrid(*(2*np.pi*np.arange(n)/n for n in box), indexing='ij')
    contact = finite(x, y, z, mass, q)[0]
    _, s0, s1, s2 = finite(x+q/2, y, z, mass, q)
    return float(np.mean(contact-s0-overlap*s1-overlap**2*s2)/(2*np.sin(q/2))**2)


def rows(coefficients, overlaps):
    return {str(a): float(np.polynomial.polynomial.polyval(a, coefficients)) for a in overlaps}


def common_empty_apparatus(samples):
    # The same apparatus is fitted with just one of the two samples at a time.
    ordered = list(samples.values())
    v2 = np.array([sample["matter_speed_squared"] for sample in ordered])
    electric = np.array([sample["electric"] for sample in ordered])
    magnetic = np.array([sample["soft_M"]["1.0"] for sample in ordered])
    rhs = v2*electric - magnetic
    bare_m, bare_e = np.linalg.solve(np.column_stack((np.ones(2), -v2)), rhs)
    total_m, total_e = magnetic + bare_m, electric + bare_e
    assert bare_e < 0 and bare_m < 0 and total_e[0] > 0 > total_e[1]
    assert np.max(abs(total_m-v2*total_e)) < 1e-14
    return dict(mass_order=[float(mass) for mass in samples], matched_rhs=rhs.tolist(),
                bare_electric=float(bare_e), bare_magnetic=float(bare_m),
                loaded_electric=total_e.tolist(), loaded_magnetic=total_m.tolist())


def calculate(p):
    assert p["J"] == 1
    qs = [math.pi/n for n in p["q_pi_denominators"]]
    coarse, fine = p["grid_orders"]
    overlaps = p["direction_overlaps"]
    report = {}
    for mass in p["masses"]:
        base, striped = bulk(fine, mass, qs)
        previous, previous_stripes = bulk(coarse, mass, qs)
        epsilon = float(base[0])
        mcurve = rows(base[1:4], overlaps)
        matter_v2 = 1 + mass
        differences = [base[1]-matter_v2*epsilon, base[2], base[3]]
        matches = [float(r.real) for r in np.polynomial.polynomial.polyroots(differences)
                   if abs(r.imag) < 1e-12 and -0.5 <= r.real <= 1]
        assert len(matches) == 1
        match = matches[0]
        finite_q = {str(n): rows(coefs, overlaps)
                    for n, coefs in zip(p["q_pi_denominators"], striped)}
        box = p["small_periodic_box"]
        checks = {}
        for overlap in (0., 1.):
            a1, a2 = p["stripe_amplitudes"]
            e0 = box_energy(box, mass, 0, overlap)
            b2 = (2*np.sin(np.pi/box[0]))**2
            values = [4*(box_energy(box, mass, a, overlap)-e0)/(a*a*b2) for a in (a1, a2)]
            extrap = (a1*a1*values[1]-a2*a2*values[0])/(a1*a1-a2*a2)
            target = raw_box_response(box, mass, overlap)
            assert abs(extrap-target) < 2e-8
            checks[str(overlap)] = dict(raw_M=target, finite_amplitude_M=values,
                                        richardson_M=extrap, zero_energy_per_cell=e0)
        report[str(mass)] = dict(electric=epsilon, soft_M_polynomial=base[1:4].tolist(),
                                matter_speed_squared=matter_v2, matching_overlap=match,
                                tree_g_over_two_at_match=(1 + mass*match)/(1+mass),
                                coherent_added_epsilon_for_match=mcurve["1.0"]/matter_v2-epsilon,
                                soft_M=mcurve, conditional_speed_squared={key: value/epsilon
                                for key, value in mcurve.items()}, stripe_M=finite_q,
                                finite_box=checks, ward_residual=float(base[4]),
                                coarse_to_fine_max=float(max(np.max(abs(base-previous)),
                                                       np.max(abs(striped-previous_stripes)))))
        assert abs(base[4]) < 1e-12 and epsilon > 0
    return dict(samples=report, common_empty_apparatus=common_empty_apparatus(report),
                quadrature_bound_per_coefficient=(
        6*p["integrand_bound"]/math.expm1(p["strip"]*fine)))


def equivalent(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, abs_tol=4e-9, rel_tol=2e-9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(json.loads((ROOT / "inputs.json").read_text("utf-8")))
    path = ROOT / "results.json"
    if args.check:
        assert equivalent(result, json.loads(path.read_text("utf-8"))), "3496 results mismatch"
        print("3496 check passed")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

