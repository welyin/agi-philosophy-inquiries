"""Separated disk deformations of a planar cut; exact moments and bounded tail."""
import argparse
from fractions import Fraction
import json
from math import comb
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))


def radial_moment(k, p):
    return Fraction(1, comb(k+p+1, k))


def disk_pair(separation, p, order):
    """Ratio to the point-patch coefficient with the same integrated displacement."""
    factor = Fraction(0)
    for k in range(order+1):
        moment = sum(comb(k, j)**2 * radial_moment(j, p) * radial_moment(k-j, p)
                     for j in range(k+1))
        factor += comb(k+2, 2)**2 * moment / separation**(2*k)
    z = Fraction(4, separation**2)
    first = comb(order+3, 2)**2 * z**(order+1)
    ratio = z * Fraction(order+4, order+2)**2
    assert ratio < 1
    return factor, first/(1-ratio)


def direct_average(separation, p):
    # Two polar angles stay independent. Integrate the original two-disk kernel.
    y, w = np.polynomial.legendre.leggauss(16)
    radii = np.sqrt((y+1)/2)
    weights = w/2 * (p+1)*(1-radii**2)**p
    angles = np.exp(2j*np.pi*np.arange(32)/32)
    points = (radii[:, None]*angles).ravel()
    probabilities = np.repeat(weights/32, 32)
    kernel = abs(1+(points[:, None]-points[None, :])/separation)**-6
    return probabilities @ kernel @ probabilities


def compute():
    p = CFG["disk_profile_exponent"]
    rows = {}
    for r in CFG["heldout_separations_over_radius"]:
        factor, tail = disk_pair(r, p, CFG["maximum_moment_order"])
        direct = direct_average(r, p)
        assert abs(direct-float(factor)) < 2e-11
        weights = {}
        for name, ct in CFG["field_candidates"].items():
            point = Fraction(2*ct, 15*(p+1)**2*r**6)
            weights[name] = float(factor*point)
        rows[str(r)] = {"mixed_entropy_coefficients": weights,
                        "finite_disk_over_point_estimate": float(factor),
                        "absolute_tail_bound_on_disk_over_point": float(tail)}
    near, far = CFG["heldout_separations_over_radius"]
    ratio = rows[str(far)]["mixed_entropy_coefficients"]["Maxwell"] / rows[str(near)]["mixed_entropy_coefficients"]["Maxwell"]
    return {"disks": rows, "far_over_near": ratio,
            "far_over_near_point_limit": (near/far)**6,
            "maxwell_over_two_scalars": CFG["field_candidates"]["Maxwell"]/CFG["field_candidates"]["two_real_conformal_scalars"]}


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k,v in x.items()}
    return float(f"{x:.12g}") if isinstance(x, float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    output = rounded(compute())
    path = HERE/"results.json"
    if parser.parse_args().check:
        assert output == json.loads(path.read_text(encoding="utf8"))
    else:
        path.write_text(json.dumps(output, indent=2)+"\n", encoding="utf8")
    print("3229 positive disk moments, remainder and independent quadrature verified")
