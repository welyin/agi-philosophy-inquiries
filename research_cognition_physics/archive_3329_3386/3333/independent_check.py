"""Ordered quartic matrix contraction, complex Haar moments and a commuting control."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def generators(n):
    j = (n - 1) / 2
    m = np.arange(-j, j + 1)
    up = np.zeros((n, n), dtype=complex)
    for i, z in enumerate(m[:-1]):
        up[i + 1, i] = math.sqrt((j - z) * (j + z + 1))
    return [0.5 * (up + up.T), (up - up.T) / (2j), np.diag(m)]


def field_and_energy(x, velocity, radius):
    f = {}
    gauss = np.zeros_like(x[0], dtype=complex)
    energy = 0.0

    def record(a, b, matrix):
        if np.any(matrix):
            f[a, b] = matrix
            f[b, a] = -matrix

    for i, (a, v) in enumerate(zip(x, velocity), start=1):
        record(0, i, v)
        energy += np.vdot(v, v).real
        gauss += a @ v - v @ a
        for j, b in enumerate(x[:i-1], start=1):
            magnetic = 1j * (a @ b - b @ a)
            record(i, j, magnetic)
            energy += np.vdot(magnetic, magnetic).real
    return f, energy / (2 * radius), np.linalg.norm(gauss)


def ordered_invariant(f, dimensions):
    # Equation (13) of hep-th/9711078. Preserve the four noncommuting orders.
    pairs = {(i, j): a @ b for i, a in f.items() for j, b in f.items()}

    def trace4(a, b, c, d):
        first = pairs.get((a, b))
        second = pairs.get((c, d))
        if first is None or second is None:
            return 0.0
        return np.sum(first * second.T).real

    terms = np.zeros(4)
    for a, b, c, d in itertools.product(range(dimensions), repeat=4):
        sign = (-1) ** ((a, b, c, d).count(0))
        ab, ac, bc = (a, b), (a, c), (b, c)
        bd, cd, da = (b, d), (c, d), (d, a)
        terms += sign * np.array([
            8 * trace4(ab, bc, cd, da),
            16 * trace4(ab, ac, bd, cd),
            -4 * trace4(ab, ab, cd, cd),
            -2 * trace4(ab, cd, ab, cd)
        ])
    return terms


def response_matrix(x, b, axis):
    identity = np.eye(len(x[0]))
    shifts = [a - b * identity if k == axis else a for k, a in enumerate(x)]
    return sum(y @ y for y in shifts)


def mechanical_moments(k, scale):
    n = len(k)
    residual = scale * (k - np.trace(k) * np.eye(n) / n)
    k2 = residual @ residual
    t2 = np.trace(k2).real
    t4 = np.trace(k2 @ k2).real
    m2 = t2 / (n * (n + 1))
    m4 = (3*t2**2 + 6*t4) / (n * (n + 1) * (n + 2) * (n + 3))
    return m2, m4


def calculate(n, cfg):
    spin = generators(n)
    m = np.diag(spin[2])
    c = (n*n - 1) / 4
    u = cfg["light_front_energy_ratio"]
    r = cfg["longitudinal_radius"]
    b = cfg["probe_separation"]
    scale = cfg["test_displacement"]**2 / r
    q0 = (2*u / c)**0.25
    e0 = n*u/r
    classical = 96*r**2*e0**2/n
    ref = 1 - 4/(3*(n*n-1))
    phases = []
    for fraction in (1.0, 0.7, 0.0):
        q = fraction*q0
        qdot = -math.sqrt(max(0, q0**4 - q**4))
        x = [q*a for a in spin]
        v = [qdot*a for a in spin]
        f, e, gauss = field_and_energy(x, v, r)
        terms = ordered_invariant(f, 4)
        force_fraction = np.sum(terms)/classical
        assert math.isclose(e, e0, rel_tol=3e-14)
        assert math.isclose(force_fraction, ref, rel_tol=3e-13)
        assert gauss < 2e-14
        m2, m4 = mechanical_moments(response_matrix(x, b, 2), scale)
        phases.append({"q_over_turning": fraction, "quartic_terms": terms.tolist(),
                       "far_force_fraction": force_fraction, "gauss_norm": gauss,
                       "mechanical_work_variance": m2,
                       "mechanical_work_fourth_central": m4})
    var = phases[0]["mechanical_work_variance"]
    kurt = phases[0]["mechanical_work_fourth_central"]/var**2
    deficit = 3-kurt
    predicted = 1 - 25*deficit**2/(9*(5*deficit + 3))
    assert math.isclose(deficit, 6/(5*(n-1)), rel_tol=2e-11)
    assert math.isclose(predicted, ref, rel_tol=1e-12)
    # Commuting control uses actual momenta and the same entire axial work matrix.
    sign = np.sign(m)
    assert np.all(sign != 0)
    zero = np.zeros((n, n))
    cloud_x = [np.diag(q0*sign*np.sqrt(c-m*m)), zero, q0*spin[2], zero]
    cloud_v = [zero, zero, zero, np.diag(sign*math.sqrt(2*u))]
    assert all(abs(np.trace(a)) < 1e-12 for a in cloud_x+cloud_v)
    f, ec, gc = field_and_energy(cloud_x, cloud_v, r)
    cloud_w = np.sum(ordered_invariant(f, 5))
    assert math.isclose(ec, e0, rel_tol=2e-14) and gc < 1e-14
    assert math.isclose(cloud_w/classical, 1, abs_tol=1e-14)
    sphere_x = [q0*a for a in spin]
    residual = np.linalg.norm(response_matrix(cloud_x,b,2)-response_matrix(sphere_x,b,2))
    orthogonal = mechanical_moments(response_matrix(cloud_x,b,1), scale)[0]
    assert residual < 1e-10 and orthogonal < 1e-22
    sphere_orthogonal = mechanical_moments(response_matrix(sphere_x, b, 1), scale)[0]
    assert math.isclose(sphere_orthogonal, var, rel_tol=1e-13)
    return {"rank": n, "phases": phases, "light_front_energy": e0,
            "light_front_momentum": n/r, "haar_deficit": deficit,
            "force_from_deficit": predicted, "cloud_relative_force": cloud_w/classical,
            "cloud_work_matrix_difference_norm": residual, "cloud_gauss_norm": gc,
            "cloud_side_work_variance": orthogonal, "sphere_side_work_variance": sphere_orthogonal,
            "sphere_radius_over_separation": q0*math.sqrt(c)/b,
            "largest_individual_field_component_over_b2": q0**2*(n-1)/(2*b*b)}


def equal(a,b):
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a, list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-11,abs_tol=1e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    data = {"ranks": [calculate(n,cfg) for n in cfg["ranks"]]}
    path = HERE/"independent_results.json"
    if args.check:
        assert equal(data,json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3333 ordered F^4, three on-shell phases, complex Haar and equal-work control verified")
