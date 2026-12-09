"""Strain work of the collective line as an eigenvalue derivative of a Hermitian matrix."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def pair_basis(size, axis, strain=0.0):
    # Midpoints in the octant use the evenness of the pair sums under reflection.
    k = np.pi * (np.arange(size) + 0.5) / size
    coords = np.ix_(k, k, k)
    t = [1.0, 1.0, np.exp(-strain)]
    r = [0.65 * ti for ti in t]
    onsite = 2 * np.sin(np.pi / 16) + 3 * 0.65
    q = [np.pi / 8 if i == axis else 0.0 for i in range(3)]

    def band(sign):
        shifted = [v + sign * qi / 2 for v, qi in zip(coords, q)]
        components = [ti * np.sin(v) for ti, v in zip(t, shifted)]
        mass = onsite - sum(ri * np.cos(v) for ri, v in zip(r, shifted))
        energy = np.sqrt(sum(v*v for v in components) + mass*mass)
        return components + [mass], energy

    plus, ep = band(+1)
    minus, em = band(-1)
    pair = ep + em
    trace = 1 + sum(v*w for v, w in zip(plus, minus)) / (ep*em)
    return (pair**2).ravel(), np.sqrt(2*pair*trace/size**3).ravel()


def static_bare(size, strain):
    pair2, v = pair_basis(size, None, strain)
    return np.sum(v*v/pair2)


def pole(pair2, v, u):
    lo, hi = 0.0, pair2.min()
    assert u * np.sum(v*v/pair2) < 1
    for _ in range(56):
        mid = (lo + hi)/2
        if u * np.sum(v*v/(pair2-mid)) > 1:
            hi = mid
        else:
            lo = mid
    s = (lo+hi)/2
    vec = v/(pair2-s)
    return s, vec/np.linalg.norm(vec)


def force_terms(size, axis, u, uprime, delta):
    pair2, v = pair_basis(size, axis)
    high, vh = pair_basis(size, axis, delta)
    low, vl = pair_basis(size, axis, -delta)
    ds, dv = (high-low)/(2*delta), (vh-vl)/(2*delta)
    s, p = pole(pair2, v, u)
    omega = np.sqrt(s)
    pv = np.sum(p*v)
    terms = np.array([np.sum(p*p*ds), -2*u*pv*np.sum(p*dv), -uprime*pv**2])/(2*omega)
    s_high, _ = pole(high, vh, u+delta*uprime)
    s_low, _ = pole(low, vl, u-delta*uprime)
    finite_difference = (np.sqrt(s_high)-np.sqrt(s_low))/(2*delta)
    np.testing.assert_allclose(terms.sum(), finite_difference, rtol=1e-6, atol=2e-8)
    if size == 4:
        mat = np.diag(pair2)-u*np.outer(v, v)
        values, vectors = np.linalg.eigh(mat)
        np.testing.assert_allclose(values[0], s, atol=2e-13)
        np.testing.assert_allclose(abs(vectors[:, 0] @ p), 1.0, atol=3e-13)
    return [omega, *terms, terms.sum()]


def compute():
    inputs = json.loads((HERE/"independent_inputs.json").read_bytes())
    step = inputs["difference_step"]
    rows = {}
    for size in inputs["octant_sizes"]:
        u = 1/static_bare(size, 0) - 1/inputs["uniform_static_response"]
        # A = d(1/X)/de = d(1/chi)/de - dU/de for the same onsite source.
        uprime = (1/static_bare(size, step)-1/static_bare(size, -step))/(2*step)
        axes = [force_terms(size, axis, u, uprime, step) for axis in (0, 2)]
        other = [force_terms(size, axis, u, uprime + inputs["additional_U_slope"], step)
                 for axis in (0, 2)]
        split = axes[1][-1] - axes[0][-1]
        shifted_split = other[1][-1] - other[0][-1]
        np.testing.assert_allclose(split, shifted_split, atol=6e-13)
        rows[str(size)] = {"U": u, "U_derivative": uprime, "transverse": axes[0],
                           "longitudinal": axes[1], "directional_difference": split,
                           "shifted_transverse_and_longitudinal": [r[-1] for r in other]}
    a, b = (rows[str(i)] for i in inputs["octant_sizes"][-2:])
    np.testing.assert_allclose(a["directional_difference"], b["directional_difference"], atol=2e-6)
    return rows


def compare(got, saved):
    for key in got:
        if isinstance(got[key], dict):
            compare(got[key], saved[key])
        else:
            np.testing.assert_allclose(got[key], saved[key], atol=6e-8, rtol=5e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    values = compute()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(values, json.loads(path.read_bytes()))
        print("3273 independent: eigenstate work and directional cancellation checked")
    else:
        path.write_text(json.dumps(values, indent=2)+"\n", encoding="utf8")
