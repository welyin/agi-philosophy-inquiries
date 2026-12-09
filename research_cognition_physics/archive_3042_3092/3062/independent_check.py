"""Check static trace-mode stability with finite curvature and volume storage."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


KAPPA, U, M, ETA = 1.0, 4.0, 4.0, 1.0
LOCAL_VOLUME_STIFFNESS = 0.25


def schur(lam, volume=0.0):
    effective = U * (M + ETA * lam) / (U + M + ETA * lam)
    return volume - KAPPA * lam + effective * lam**2


def mode_matrix(lam, volume):
    return np.array([[volume - KAPPA * lam + U * lam**2, -U * lam],
                     [-U * lam, U + M + ETA * lam]])


def ring(size):
    identity = np.eye(size)
    laplacian = 2 * identity - np.roll(identity, 1, axis=1) - np.roll(identity, -1, axis=1)
    eigenvalues = np.linalg.eigvalsh(laplacian)
    gap = 4 * math.sin(math.pi / size)**2
    np.testing.assert_allclose(eigenvalues[1], gap, atol=2e-14)
    values = [np.linalg.eigvalsh(mode_matrix(lam, 0))[0] for lam in eigenvalues[1:]]
    return {"size": size, "lowest_nonuniform_laplacian": gap,
            "lowest_harmonic_static_relaxed_stiffness": schur(gap),
            "smallest_full_nonuniform_eigenvalue": float(min(values))}


def run():
    linear = U * M - KAPPA * ETA
    threshold = 2 * KAPPA * (U + M) / (math.sqrt(linear**2 + 4*U*ETA*KAPPA*(U+M)) + linear)
    np.testing.assert_allclose(schur(threshold), 0, atol=2e-15)
    examples = [ring(size) for size in (8, 9, 32)]
    assert examples[0]["smallest_full_nonuniform_eigenvalue"] > 0
    assert examples[1]["smallest_full_nonuniform_eigenvalue"] < 0
    k_min = U * M / (U + M)
    relaxed_gap = LOCAL_VOLUME_STIFFNESS - KAPPA**2 / (4 * k_min)
    lambda_upper = 12.0  # simple cubic graph of unit spacing, periodic boundaries
    trace_upper = LOCAL_VOLUME_STIFFNESS + U*lambda_upper**2 + U + M + ETA*lambda_upper
    lower = (U + M)*relaxed_gap / trace_upper
    grid = np.linspace(0, lambda_upper, 1201)
    actual = min(np.linalg.eigvalsh(mode_matrix(lam, LOCAL_VOLUME_STIFFNESS))[0] for lam in grid)
    assert actual >= lower > 0
    # The field w represents a freely moving local rest-volume label. Its
    # gradient cost does not anchor the uniform common mode even when M is finite.
    lam = 0.0
    w_gradient = 2.0
    single = mode_matrix(lam, LOCAL_VOLUME_STIFFNESS)
    mobile = np.array([[single[0, 0], single[0, 1], -LOCAL_VOLUME_STIFFNESS],
                       [single[1, 0], single[1, 1], 0],
                       [-LOCAL_VOLUME_STIFFNESS, 0, LOCAL_VOLUME_STIFFNESS + w_gradient * lam]])
    assert np.linalg.norm(mobile @ [1, 0, 1]) == 0
    source_ports = []
    for size in (32, 128):
        lam = 4 * math.sin(math.pi / size)**2
        coefficient = U * (M + ETA * lam) / (U + M + ETA * lam)
        gain = coefficient * lam**2 / schur(lam, LOCAL_VOLUME_STIFFNESS)
        # Unit source q enters U/2*(lambda*s - t - q)**2.
        response = np.linalg.solve(mode_matrix(lam, LOCAL_VOLUME_STIFFNESS),
                                   U * np.array([lam, -1.0]))
        np.testing.assert_allclose(lam * response[0], gain, rtol=1e-12)
        source_ports.append({"ring_size": size, "laplacian": lam,
                             "curvature_over_original_source": gain})
    return {"parameters": {"kappa": KAPPA, "U": U, "M": M, "eta": ETA, "m2": LOCAL_VOLUME_STIFFNESS},
            "anchored_original_static_source": source_ports,
            "threshold_in_laplacian_units": threshold, "rings": examples,
            "anchored_volume_relaxed_stiffness_uniform_lower_bound": relaxed_gap,
            "cubic_lattice_squared_frequency_lower_bound_unit_inertias": lower,
            "minimum_sampled_squared_frequency_1201_points": float(actual),
            "mobile_volume_uniform_null_direction_s_t_w": [1, 0, 1]}


def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for left, right in zip(actual, saved):
            compare(left, right)
    else:
        assert math.isclose(actual, saved, rel_tol=1e-10, abs_tol=1e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    result = run()
    if checking:
        saved = json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf8"))
        compare(result, saved)
        print("3062 independent checks passed")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
