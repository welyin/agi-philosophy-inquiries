"""Gaussian oscillator quadrature for a bounded rotationally invariant four-body alternative."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def transition(order):
    # Probabilists' Hermite measure: the ground-state position variance is one per axis.
    nodes, weights = np.polynomial.hermite_e.hermegauss(order)
    x, y = np.meshgrid(nodes, nodes, indexing="ij")
    probability = np.outer(weights, weights)/(2*np.pi)
    radius2 = x*x+y*y
    vector = np.stack((x, y, np.zeros_like(x)), axis=-1)
    tensor = vector[..., :, None]*vector[..., None, :] - radius2[..., None, None]*np.eye(3)/3
    tensor *= np.exp(-radius2/2)[..., None, None]
    states = np.stack(((x*x-y*y)/2, x*y))
    matrix = np.einsum("xy,axy,xyij->aij", probability, states, tensor)
    return np.einsum("aij,bij->ab", matrix, matrix)


def envelope(distance, calibrated_limit):
    excess = distance**2-calibrated_limit**2
    if excess <= 0:
        return 0.
    return math.exp(-distance**2/2-1/excess**2)


def calculate():
    calibration_limit, strength = 1.2, 0.02
    first, second = transition(40), transition(64)
    expected = np.eye(2)/32
    np.testing.assert_allclose(first, expected, atol=2e-12, rtol=0)
    np.testing.assert_allclose(second, expected, atol=2e-14, rtol=0)
    radii = [.5, 1., calibration_limit, 1.6, 2.]
    increments = [strength*envelope(r, calibration_limit)*second[0, 0] for r in radii]
    return {"round": 2330, "ground_position_rms_as_length_unit": 1.,
            "outer_edge_of_fixed_center_calibrations": calibration_limit,
            "four_body_strength_in_paid_gap_units": strength, "center_separations": radii,
            "two_polarization_exchange_changes_in_gap_units": [round(float(x), 11) for x in increments],
            "gaussian_contraction_on_each_polarization": 1/32,
            "interaction_norm_bound_over_all_separations": round(8*strength/(3*math.e**2), 11),
            "new_physical_measurement": False}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    raw = (json.dumps(calculate(), indent=2, allow_nan=False)+"\n").encode()
    dest = HERE/"four_body_results.json"
    if args.check:
        if raw != dest.read_bytes():
            raise ValueError("Four-body comparison changed")
    else:
        with dest.open("xb") as out:
            out.write(raw)
    print("2330 four body", hashlib.sha256(raw).hexdigest()[:12])
