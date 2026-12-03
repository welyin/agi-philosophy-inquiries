"""Finite-transfer proton stress, and a separate Einstein-exchange probe of its D term."""
import argparse
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
METRIC = np.diag([1., -1., -1., -1.])


def trace(tensor):
    return np.trace(METRIC @ tensor)


def contract(left, right):
    return np.sum((METRIC @ left @ METRIC) * right)


def fits(source, q2, family):
    if family == "dipole":
        return {name: a / (1 + q2 / mass**2)**2
                for name, (a, mass) in source["dipole_alpha_mass_GeV"].items()}
    threshold = 4 * source["pion_mass_GeV"]**2
    pivot = threshold * (1 - sqrt(1 + source["cutoff_in_z_map_GeV_squared"]/threshold))
    u, v = sqrt(threshold + q2), sqrt(threshold - pivot)
    z = (u - v) / (u + v)
    return {name: a + z*(b + z*c)
            for name, (a, b, c) in source["z_coefficients"].items()}


def exchange_test(q2, total):
    q = np.array([0., 0., 0., sqrt(q2)])
    momentum_sq = q @ METRIC @ q
    tensor = total*(np.outer(q, q) - METRIC*momentum_sq)
    shear = tensor[3, 3] - (tensor[1, 1] + tensor[2, 2])/2
    np.testing.assert_allclose(shear, q2*total)
    np.testing.assert_allclose((METRIC @ q) @ tensor, 0, atol=2e-15)
    gauge_vector = np.array([0.3, 0.5, -0.4, 0.7])
    pure_gauge = np.outer(q, gauge_vector) + np.outer(gauge_vector, q)
    np.testing.assert_allclose(contract(tensor, pure_gauge), 0, atol=2e-15)
    # Conserved at this spacelike transfer. These dimensionless source tensors
    # compare kernels, without assigning a laboratory amplitude or probe efficiency.
    sources = {"rest": np.diag([1., 0., 0., 0.]),
               "transverse_null": np.outer([1., 1., 0., 0.], [1., 1., 0., 0.]),
               "anisotropic": np.diag([2., 0.25, 0.5, 0.])}
    amplitudes = {}
    for name, source in sources.items():
        np.testing.assert_allclose((METRIC @ q) @ source, 0)
        amplitude = (contract(tensor, source) - trace(tensor)*trace(source)/2)/momentum_sq
        np.testing.assert_allclose(amplitude, total*trace(source)/2, atol=1e-14)
        amplitudes[name] = round(float(amplitude), 10)
    return amplitudes


def run():
    source = json.loads((HERE/"independent_inputs.json").read_bytes())
    output = {}
    for family in ("dipole", "z_expansion"):
        transfers = []
        ratios = []
        for q2 in source["Q_squared_GeV_squared"]:
            d = fits(source, q2, family)
            total = sum(d.values())
            ratios.append(total/d["g"])
            transfers.append({"Q2_GeV2": q2, "D_q": round(d["q"], 10), "D_g": round(d["g"], 10),
                              "signed_shear_total_GeV2": round(q2*total, 10),
                              "signed_shear_gluon_GeV2": round(q2*d["g"], 10),
                              "scaled_exchange_kernels": exchange_test(q2, total)})
        output[family] = {"transfers": transfers,
                          "total_vs_gluon_shape_double_ratio": round(ratios[1]/ratios[0], 10)}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    result = (json.dumps(run(), indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode()
    path = HERE/"independent_results.json"
    if checking:
        if path.read_bytes() != result:
            raise SystemExit("independent result differs")
    else:
        path.write_bytes(result)
    print("2298 independent", sha256(result).hexdigest()[:12])
