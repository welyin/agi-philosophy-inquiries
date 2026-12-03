"""Reconstruct tau helicity information from normalized angular laws."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))


def cap_response(axis, gram, product, ratio, threshold):
    """Unit exposure averaged over a uniformly observed cap."""
    mu = (1 + threshold) / 2
    zz = (1 + threshold + threshold**2) / 3
    xx = (1 - zz) / 2
    return (1 + (ratio - 1) * (xx + (zz - xx) * (axis @ gram @ axis))
            + mu * product * axis[2])


def cap_recover(reads, ratio, threshold):
    plus, minus = reads[:, 0], reads[:, 1]
    even = (plus + minus) / 2
    mu = (1 + threshold) / 2
    zz = (1 + threshold + threshold**2) / 3
    xx = (1 - zz) / 2
    a = 1 + (ratio - 1) * xx
    b = (ratio - 1) * (zz - xx)
    gxx, g45 = (even[:2] / even[2] - 1) * a / b
    return np.array([2 * gxx - 1, 2 * g45 - 1,
                     (plus[2] - minus[2]) * a / (2 * mu * even[2])])


def full_moments(masses, grams, products, intensities):
    """Quadrature of unnormalized event weights, including variable invariant mass."""
    z, weights = np.polynomial.legendre.leggauss(5)
    az = 2 * math.pi * np.arange(12) / 12
    directions = np.array([[math.sqrt(1-u*u)*math.cos(v),
                            math.sqrt(1-u*u)*math.sin(v), u] for u in z for v in az])
    weights = np.repeat(weights / 24, 12)
    tensor = np.zeros((3, 3))
    norm = signed = 0.0
    for delta, gram, prod, intensity in zip(masses, grams, products, intensities):
        mass_weight = 1 + delta * np.einsum("ni,ij,nj->n", directions, gram, directions)
        counts = intensity * weights * (mass_weight + prod * directions[:, 2])
        norm += counts.sum() / (1 + delta/3)
        signed += 3 * counts @ directions[:, 2]
        tensor += 15 / (2 * delta) * (np.einsum("n,ni,nj->ij", counts, directions, directions)
                                      - np.eye(3) * counts.sum() / 3)
    return tensor/norm + np.eye(3)/3, signed/norm


def summarize():
    e = CONFIG["example"]
    gram = np.diag([*e["gram_diagonal"], 0.0])
    gram[0, 1] = gram[1, 0] = e["gram_offdiag"]
    cap_cos = e["cone_min_cosine"]
    axes = np.array([[1., 0., 0.], [2**-.5, 2**-.5, 0.], [0., 0., 1.]])
    d = e["measured_h_times_v"]
    reads = np.array([[cap_response(s * v, gram, d, e["ratio_mtau2_to_s"], cap_cos)
                       for s in (1, -1)] for v in axes])
    x, y, product = cap_recover(reads, e["ratio_mtau2_to_s"], cap_cos)
    vmax = math.sqrt(1 - x*x - y*y)
    # Two inequivalent unresolved sources, identical cap counts and entire angular law.
    competitors = []
    for h in (-1., -.5, .5, 1.):
        v = product/h
        density = gram[:2, :2].astype(complex)
        density[0, 1] -= .5j*v
        density[1, 0] += .5j*v
        eig = np.linalg.eigvalsh(density)
        assert eig.min() > -1e-12
        competitors.append({"h":h, "v":round(v, 12), "rho_eigenvalues":eig.tolist()})
    axes2 = np.array([[.5, .2, 0], [.2, .5, 0], [0, 0, 0]])
    mix = (.45, .55)
    gm, pm = full_moments([.4, 1.7], [gram, axes2], [d, .25], mix)
    assert np.allclose(gm, mix[0]*gram+mix[1]*axes2) and abs(pm-(mix[0]*d+mix[1]*.25))<1e-12
    eps = e["precision_abs"]
    min_norm_sq = sum(max(0., abs(u)-eps["linear_stokes_components"])**2 for u in (x, y))
    robust = max(0., abs(product)-eps["odd_product"])/math.sqrt(1-min_norm_sq)
    three, pair = CONFIG["three_pion"], CONFIG["rho_pair"]
    sigma = math.hypot(*three["errors"])
    sig2 = math.hypot(*pair["errors"])
    signed_hi = min(1, three["h"]+2*sigma)
    signed_lo = max(-1, three["h"]-2*sigma)
    square_lo, square_hi = max(0., pair["h_squared"]-2*sig2), min(1., pair["h_squared"]+2*sig2)
    root_lo = math.sqrt(square_lo)
    assert signed_hi < -0.5 and signed_lo == -1 and -root_lo < signed_hi
    assert abs(product/vmax + .5) < 1e-12
    obj = {"round":2554,"three_pion_h_physical_two_width":[signed_lo,signed_hi],
           "squared_holdout":pair["h_squared"],
           "three_pion_predicts_h_squared_two_width":[signed_hi*signed_hi,1],
           "rho_pair_h_squared_physical_two_width":[square_lo,square_hi],
           "negative_sign_plus_rho_upper_right_fraction_at_two_width":(1-root_lo)/2,
           "three_pion_alone_upper_right_fraction_at_two_width":(1+signed_hi)/2,
           "example":{"cap_counts_per_common_exposure":reads.tolist(),"stokes_even_and_odd_product":[x,y,product],
           "sharp_lower_abs_h":abs(product)/vmax,"finite_box_lower_abs_h":robust,
           "matching_states":competitors,"variable_mass_weighted_tensor":gm.tolist(),
           "variable_mass_signed_product":pm}}
    return obj


def rounded(obj):
    if isinstance(obj, dict): return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj, list): return [rounded(v) for v in obj]
    if isinstance(obj, float):
        val = round(obj, 10)
        return val if val else 0.0
    return obj


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result=json.dumps(rounded(summarize()), ensure_ascii=False, sort_keys=True, indent=2)+"\n"
    path=ROOT/"results.json"
    if parser.parse_args().check:
        if path.read_text(encoding="utf-8") != result: raise SystemExit("2554 result drift")
    else:
        path.write_text(result, encoding="utf-8")
    print("2554 main", hashlib.sha256(result.encode()).hexdigest()[:12])
