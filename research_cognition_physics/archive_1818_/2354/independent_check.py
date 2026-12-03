"""Round 2354. Angular quadrature, angular-momentum sectors and recoil noise."""
import argparse
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np


def sphere_quadrature():
    cosines, weights = np.polynomial.legendre.leggauss(5)
    phi_count = 12
    phi = 2 * np.pi * np.arange(phi_count) / phi_count
    cosine = np.repeat(cosines, phi_count)
    phi = np.tile(phi, len(cosines))
    sine = np.sqrt(1 - cosine**2)
    nodes = np.column_stack((sine * np.cos(phi), sine * np.sin(phi), cosine))
    return nodes, np.repeat(weights / (2 * phi_count), phi_count)


def cubic_rotations():
    rotations = []
    for perm in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            rotation = np.eye(3)[list(perm)] @ np.diag(signs)
            if np.linalg.det(rotation) > 0:
                rotations.append(rotation)
    assert len(rotations) == 24
    return rotations


def run():
    nodes, weights = sphere_quadrature()
    effects = 1.5 * (np.eye(3) - nodes[:, :, None] * nodes[:, None, :])
    quadrupole = (3 * (nodes @ nodes.T) ** 2 - 1) / 2
    witness = np.einsum("ij,i,j,iab,jcd->acbd", quadrupole, weights, weights,
                        effects, effects, optimize=True).reshape(9, 9)
    identity = np.eye(9)
    swap = identity.reshape(3, 3, 3, 3).swapaxes(0, 1).reshape(9, 9)
    scalar = np.eye(3).ravel() / np.sqrt(3)
    p0 = np.outer(scalar, scalar)
    p1 = (identity - swap) / 2
    p2 = identity - p0 - p1
    assert np.allclose(witness, 0.10 * p0 - 0.05 * p1 + 0.01 * p2, atol=1e-13)
    eigenvalues = [np.trace(proj @ witness) / np.trace(proj) for proj in (p0, p1, p2)]

    # Long-wave photon recoil is the unit. Wavelengths come from round 2351.
    p = 1.0
    q = 551.3 / 422.7
    a = p * p + q * q
    b = np.sqrt(0.6 * p * p * q * q / a)
    initial = np.array([0, 0, b])
    vector_momenta = p * nodes[:, None, :] + q * nodes[None, :, :]
    final_sq = np.sum((initial - vector_momenta) ** 2, axis=-1)
    dipole_x = np.array([1, 0, 0])
    dipole_z = np.array([0, 0, 1])

    def moments(axis):
        probabilities = weights * np.einsum("a,iab,b->i", axis, effects, axis)
        pairs = np.outer(probabilities, probabilities)
        assert np.isclose(np.sum(pairs), 1)
        return np.array([np.sum(pairs * quadrupole), np.sum(pairs * final_sq),
                         np.sum(pairs * final_sq**2)])

    def radial_estimate(row):
        # Subtract cross terms for conditionally isotropic recoil.
        fourth = row[2] - b**4 - (10 / 3) * a * b**2
        return 3 * (fourth - a**2) / (8 * p * p * q * q) - 0.5

    orthogonal = moments(dipole_x)
    parallel = moments(dipole_z)
    rotated = np.mean([moments(rotation @ dipole_x) for rotation in cubic_rotations()], axis=0)
    for case in (orthogonal, parallel, rotated):
        assert np.isclose(case[0], 0.04) and np.isclose(case[1], a + b**2)
    assert np.allclose([radial_estimate(row) for row in (orthogonal, parallel, rotated)],
                       [0.10, -0.08, 0.04], atol=1e-12)

    # Operational uncertainty example, chosen before looking at a physical source.
    reported = 0.08
    one_sided_budget = 0.005
    b_rms_bound = 0.30
    max_bias = a * b_rms_bound**2 / (10 * p**2 * q**2)
    lower_w = reported - one_sided_budget - max_bias
    lower_fraction = max(0.0, (lower_w - 0.01) / 0.09)
    mix = lower_fraction * p0 + (1 - lower_fraction) * p2 / 5
    assert np.isclose(np.trace(witness @ mix), lower_w)

    def rounded(value):
        return round(float(value), 12)

    return {"round": 2354, "status": "model calculation; no new atom recoil data",
            "sector_J012_dimensions": [int(round(np.trace(s))) for s in (p0, p1, p2)],
            "sector_J012_W": list(map(rounded, eigenvalues)),
            "separable_W_interval": [-0.02, 0.04],
            "wavelengths_nm": [551.3, 422.7], "q_over_p": rounded(q),
            "initial_momentum_norm_over_p": rounded(b),
            "recoil_external_axis": {
                "true_W_all_cases": rounded(orthogonal[0]),
                "apparent_W_axis_perpendicular_parallel_24rotations":
                [rounded(radial_estimate(row)) for row in (orthogonal, parallel, rotated)],
                "second_moment_all_cases_in_p_squared": rounded(orthogonal[1])},
            "hypothetical_error_budget": {"raw_W": reported, "one_sided_error": one_sided_budget,
                "rms_initial_momentum_bound_over_p": b_rms_bound,
                "max_upward_bias": rounded(max_bias), "true_W_lower": rounded(lower_w),
                "scalar_sector_fraction_lower": rounded(lower_fraction)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check_only = parser.parse_args().check
    result = (json.dumps(run(), indent=2, allow_nan=False) + "\n").encode("utf-8")
    output = Path(__file__).with_name("independent_results.json")
    if check_only:
        if output.read_bytes() != result:
            raise SystemExit("2354 independent result mismatch")
    else:
        with output.open("xb") as stream:
            stream.write(result)
    print("2354 independent", sha256(result).hexdigest()[:12])
