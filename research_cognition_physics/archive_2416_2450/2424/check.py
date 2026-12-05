"""Finite light sheets through a compact, conserved load; joined receipt counts."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def profile(coords, sizes, axis):
    """Normalised compact C2 bump, its first and second axial derivatives."""
    profiles = []
    for coordinate, size in zip(coords, sizes):
        t = coordinate / size
        norm = 35 / (32 * size)
        profiles.append((norm * (1-t*t)**3,
                         -6 * norm * t * (1-t*t)**2 / size,
                         norm * (-6+36*t*t-30*t**4) / size**2))
    other = np.prod([profiles[i][0] for i in range(3) if i != axis], axis=0)
    return tuple(other * p for p in profiles[axis])


def raw_sheet(config, axis, view, time, order):
    sizes = np.array([float(F(x)) for x in config["half_sizes"]])
    node, weight = np.polynomial.legendre.leggauss(order)
    coords = np.array(np.meshgrid(*[s*node for s in sizes], indexing="ij"))
    weights = np.einsum("i,j,k->ijk", weight, weight, weight) * sizes.prod()
    normal, v = ([float(F(x)) for x in view[key]] for key in ("n", "v"))
    time_local = time + np.einsum("i,ijkl->jkl", normal, coords)
    assert time_local.min() > 0 and time_local.max() < float(F(config["pulse"]))
    pixel = np.einsum("i,ijkl->jkl", v, coords)
    density, first, second = profile(coords, sizes, axis)
    # Choose the same integrated stress for either mounting. For axis x this
    # is precisely two lobes carrying opposite impulses +/- f t.
    lever = 32 * sizes[0] / 35
    projection = normal[axis]
    load = lever * (time_local**2/2 * second + 2*projection*time_local*first
                    + projection**2*density)
    return np.array([np.sum(weights * load * pixel**k) for k in (0, 1, 2)])


def compute():
    config = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    # Six axial beams resolve the even diagonal combinations and three currents;
    # three diagonal beams resolve the off-diagonal spatial stresses.
    axes = np.eye(3)
    diagonals = (axes + np.roll(axes, 1, axis=0)) / np.sqrt(2)
    n = np.vstack([axes, -axes, diagonals])
    matrix = np.column_stack([np.ones(9), -2*n, n*n, 2*n*np.roll(n, 1, axis=1)])
    assert np.linalg.matrix_rank(matrix) == 9
    assert np.allclose(matrix @ np.array([-1,0,0,0,1,1,1,0,0,0]), 0)
    source = json.loads((next(HERE.parent.parent.glob("archive_*/" + str(config["source_round"]))) / "results.json")
                        .read_text(encoding="utf-8"))
    den = source["denominator_all_six"]
    signed = {}
    for flag in ("first_one", "both_one"):
        signed[flag] = sum(int(s) * counts[flag] for s, counts
                           in source["trained_and_direct_receipts"].items())
    assert (den, signed["first_one"], signed["both_one"]) == (38092, 1008, 336)
    centre, step = (float(F(config[key])) for key in ("sample_centre", "sample_step"))
    lever = F(32,35)*F(config["half_sizes"][0])
    samples = {}
    for label in ("input_screen", "withheld_screen"):
        view = config[label]
        n,v = ([F(c) for c in view[key]] for key in ("n", "v"))
        assert sum(x*y for x,y in zip(n,v)) == 0
        assert sum(x*x for x in n) == sum(x*x for x in v) == 1
        samples[label] = {}
        for axis in (0, 2):
            target = v[axis]**2
            for order in (7, 13):
                values = np.array([raw_sheet(config, axis, view, centre + tick*step, order)
                                   for tick in (-1, 0, 1)])
                assert np.max(np.abs(values[:, :2])) < 3e-11
                response = (values[2,2]-2*values[1,2]+values[0,2])/(2*float(lever)*step**2)
                assert abs(response - float(target)) < 3e-10
            samples[label]["x" if axis == 0 else "z"] = str(target)
    count_ratio = F(signed["both_one"],signed["first_one"])
    blind = count_ratio * F(samples["withheld_screen"]["x"])
    alternative = blind + count_ratio * F(samples["withheld_screen"]["z"])
    residual = F(signed["first_one"],den) * (alternative-blind)
    tol = F(config["one_aggregate_absolute_error_example"])
    assert 2*tol*(1+blind) < residual
    # A transverse, independently loaded branch is exactly invisible pointwise
    # in the z-view: integrating the full z derivative twice gives zero.
    holes = {}
    nodes, weights = np.polynomial.legendre.leggauss(11)
    sizes = [float(F(x)) for x in config["half_sizes"]]
    for k, (cx,cy) in enumerate(((0.0,0.0),(.4,-.3),(.25,.75))):
        coords = (np.full_like(nodes, cx*sizes[0]), np.full_like(nodes, cy*sizes[1]),
                  nodes*sizes[2])
        b, bp, bpp = profile(coords,sizes,2)
        local_time = centre+coords[2]
        raw = np.sum(weights*(local_time**2 * bpp/2 +2*local_time*bp + b)*sizes[2])
        assert abs(raw) < 2e-7
        holes[str(k)] = 0
    return {"all_six": den, "signed_counts": signed, "lever": str(lever),
            "normalised_three_sheet_responses_by_force_axis": samples,
            "exact_z_mode_normal_view_at_three_pixels": holes,
            "quadrature_orders": [7, 13], "raw_holdout_ratio": str(blind),
            "hidden_support_alternative_ratio": str(alternative),
            "alternative_residual_all_starts": str(residual),
            "one_model_residual_error": str(tol*(1+blind)),
            "positive_separation_after_both_error_bands": str(residual-2*tol*(1+blind))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(compute(),ensure_ascii=False,indent=2)+"\n").encode()
    path = HERE/"results.json"
    if args.check or path.exists():
        assert payload == path.read_bytes()
    else:
        path.write_bytes(payload)
    print("2424", sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
