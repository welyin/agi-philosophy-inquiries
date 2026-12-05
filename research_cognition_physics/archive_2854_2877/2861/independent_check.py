"""Check physical Gaussian copy moments, half-line CTM and area-preserving work."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent


def one_axis(count, spacing):
    indices = np.arange(count // 2 + 1)
    multiplicities = np.full(len(indices), 2)
    multiplicities[0] = multiplicities[-1] = 1
    return (2 * np.sin(math.pi * indices / count) / spacing)**2, multiplicities


def restricted_covariances(omega, distance):
    # The factors of 1/2 are omitted: X and P are twice the vacuum covariances.
    x = np.fft.irfft(1 / omega, axis=-1)
    p = np.fft.irfft(omega, axis=-1)
    return x[:, distance], p[:, distance]


def product_entropy(omega, distance):
    x, p = restricted_covariances(omega, distance)
    signs_x, logx = np.linalg.slogdet(x)
    signs_p, logp = np.linalg.slogdet(p)
    assert (signs_x == 1).all() and (signs_p == 1).all()
    return (logx + logp) / 2


def entropy_strain_slope(omega, strain, distance):
    # d(omega)/d(epsilon) = (qy^2-qx^2)/omega. Trace the actual reduced covariance.
    x, p = restricted_covariances(omega, distance)
    dx = np.fft.irfft(-strain[:,None]/omega**3, axis=-1)[:,distance]
    dp = np.fft.irfft(strain[:,None]/omega, axis=-1)[:,distance]
    return (np.trace(np.linalg.solve(x, dx), axis1=1, axis2=2)
            + np.trace(np.linalg.solve(p, dp), axis1=1, axis2=2)) / 2


def mode_witness(omega, distance):
    x, p = restricted_covariances(omega[None, :], distance)
    ch = np.linalg.cholesky(x[0])
    square = ch.T @ p[0] @ ch
    nu = np.sqrt(np.linalg.eigvalsh(square)) / 2
    assert nu.min() > .5 - 2e-13
    p2 = math.exp(-sum(np.log(2 * nu)))
    p3 = math.exp(-sum(np.log(3 * nu**2 + .25)))
    return {"purity": p2, "third": p3, "antisymmetric_probability": (1-3*p2+2*p3)/6}


def elliptic_agm(complement):
    x = np.ones_like(complement)
    y = complement
    for _ in range(12):
        x, y = (x + y) / 2, np.sqrt(x*y)
    return math.pi / (2*x)


def half_chain_ctm(masses, spacing):
    # The density matrix is a product of bosonic modes with gaps (2j+1)*epsilon.
    k = np.exp(-2*np.arcsinh(spacing*masses/2))
    gap = math.pi * elliptic_agm(k) / elliptic_agm(np.sqrt(1-k**2))
    result = np.zeros_like(masses)
    for j in range(16):
        q = np.exp(-(2*j + 1) * gap)
        result += np.log1p(q) - np.log1p(-q)
    next_q = np.exp(-33 * gap)
    tail = 2 * next_q / ((1 - next_q) * (1 - np.exp(-2*gap)))
    assert tail.max() < 1e-18
    return result


def section(lx, ly, a):
    n = round(8/a)
    qx, wx = one_axis(round(lx/a), a)
    qy, wy = one_axis(round(ly/a), a)
    qz, wz = one_axis(2*n, a)
    transverse_sq = (qx[:, None] + qy).ravel()
    weights = (wx[:, None]*wy).ravel()
    strain = (qy[None, :] - qx[:, None]).ravel()
    distances = np.abs(np.arange(n)[:, None] - np.arange(n))
    entropies, strain_slopes = [], []
    for start in range(0, len(weights), 64):
        mass_sq = 1 + transverse_sq[start:start+64]
        omega = np.sqrt(mass_sq[:, None]+qz)
        values = product_entropy(omega, distances)
        entropies.extend(values)
        if a == .25:
            strain_slopes.extend(entropy_strain_slope(omega, strain[start:start+64], distances))
    finite = math.fsum(float(s*w) for s,w in zip(entropies, weights))
    ctm = half_chain_ctm(np.sqrt(1 + transverse_sq), a)

    # Symmetric differences of the mode energies, in units of m_h, at actual
    # strained physical circumferences. Complete material, including both halves.
    def work(h):
        dx = qx.astype(np.longdouble)[:, None, None]
        dy = qy.astype(np.longdouble)[None, :, None]
        dz = qz.astype(np.longdouble)[None, None, :]
        e = np.exp(2*np.longdouble(h))
        freq_plus = np.sqrt(1 + dx/e + dy*e + dz)
        freq_minus = np.sqrt(1 + dx*e + dy/e + dz)
        # Rationalizing the frequency difference avoids subtracting vacuum sums.
        slope = ((dy - dx) * np.sinh(2*np.longdouble(h)) /
                 (2*h*(freq_plus+freq_minus)))
        return float(np.sum(slope * wx[:,None,None]*wy[None,:,None]*wz[None,None,:],
                            dtype=np.longdouble))
    coarse, fine = work(.002), work(.001)
    result = {"whole_region_S2": finite, "per_interface_finite_S2": finite/2,
            "half_line_CTM_S2": math.fsum(float(v*w) for v,w in zip(ctm, weights)),
            "strain_energy_slope_over_m": (4*fine-coarse)/3,
            "finite_strain_slopes": [coarse, fine],
            "cosine_x1_y0": mode_witness(np.sqrt(1 + qx[1] + qz), distances)}
    if strain_slopes:
        result["whole_region_dS2_depsilon"] = math.fsum(float(s*w) for s,w in zip(strain_slopes,weights))
    return result


def continuum(lengths, order, dimension):
    # Subtract the zero winding vacuum piece before evaluating the finite terms.
    # K_nu(R) = integral exp(-R cosh t) cosh(nu*t) dt.
    from itertools import product
    nodes, weights = np.polynomial.legendre.leggauss(64)
    t, wt = 3*(nodes + 1), 3*weights
    summed = []
    box = 21
    for indices in product(range(box+1), repeat=dimension):
        radii_sq = [(i*l)**2 for i,l in zip(indices,lengths)]
        rr = math.sqrt(sum(radii_sq))
        if not rr or rr > 64:
            continue
        bessel = np.dot(wt, np.exp(-rr*np.cosh(t))*np.cosh(order*t))
        term = 2**sum(i > 0 for i in indices)*bessel/rr
        if dimension == 3:
            term *= (radii_sq[0]-radii_sq[1])/rr**2
        summed.append(term)
    factor = math.prod(lengths)/(4*math.pi**2 if dimension==3 else 16*math.pi)
    return factor*math.fsum(summed)


def run():
    old = json.loads((HERE.parent/"2857"/"inputs.json").read_text("utf-8"))
    blocks = {}
    for a in (.5, .25, .125):
        values = {key: section(*rect, a) for key,rect in
                  old["rectangles_in_inverse_higgs_mass"].items()}
        square, narrow = values["square"], values["narrow"]
        delta = narrow["per_interface_finite_S2"] - square["per_interface_finite_S2"]
        delta_ctm = narrow["half_line_CTM_S2"] - square["half_line_CTM_S2"]
        assert abs(delta-delta_ctm) < 3e-6
        assert abs(square["strain_energy_slope_over_m"]) < 1e-8
        assert min(v["cosine_x1_y0"]["antisymmetric_probability"] for v in values.values()) > 0
        blocks[str(a)] = {"sections":values, "finite_shape_difference":delta,
                          "half_line_shape_difference":delta_ctm}
    shape = {}
    for name, rect in old["rectangles_in_inverse_higgs_mass"].items():
        shape[name] = {"continuum_vacuum_strain_slope_over_m": continuum([*rect,16],3,3),
                       "continuum_halfspace_S2_nonzero_winding": continuum(rect,1,2)}
    shape["continuum_S2_difference"] = (shape["narrow"]["continuum_halfspace_S2_nonzero_winding"]
                                         - shape["square"]["continuum_halfspace_S2_nonzero_winding"])
    blocks["continuum_holdout"] = shape
    return blocks


def compare(actual, expected):
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(compare(v, expected[k]) for k,v in actual.items())
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(compare(v,w) for v,w in zip(actual,expected))
    return math.isclose(actual, expected, rel_tol=3e-10, abs_tol=4e-9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    path = HERE/"independent_results.json"
    if args.write:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.check or not args.write:
        assert compare(result,json.loads(path.read_text("utf-8")))
    print("2861 independent finite covariance, CTM and shape-work checks passed")
