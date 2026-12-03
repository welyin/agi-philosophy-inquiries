"""Static conserved sources: what complete light rays and a local tidal test identify."""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def frequency_response():
    # Coordinates are (energy, stress_11, stress_22, stress_12) at spatial p != 0.
    angles = np.arange(8) * np.pi / 8
    c, s = np.cos(angles), np.sin(angles)
    rows = np.column_stack([np.ones(len(c)), c*c, s*s, 2*c*s])
    null_vector = np.array([1, -1, -1, 0])
    tidal = np.array([1, 1, 1, 0])  # R_00/(4 pi G)
    assert np.linalg.matrix_rank(rows) == 3
    assert np.allclose(rows @ null_vector, 0)
    assert np.allclose(rows[6], rows[0] + rows[4] - rows[2])
    assert np.linalg.matrix_rank(np.vstack([rows, tidal])) == 4
    unknown = np.array([0.7+0.2j, -0.4j, 0.2, 0.5+0.7j])
    matrix = np.vstack([rows[[0, 2, 4]], tidal])
    assert np.allclose(np.linalg.solve(matrix, matrix @ unknown), unknown)
    return {"null_only_rank": 3, "null_plus_timelike_rank": 4,
            "invisible_direction": null_vector.tolist(),
            "independent_observables_per_nonzero_wavevector": 4}


def profile_stress(x):
    # F=(1-|x|^2)^4 on the open ball. F, its first three derivatives
    # vanish at its edge. Set the length and material amplitude to unity.
    q = 1.0 - x @ x
    if q <= 0:
        return 0.0, 0.0, np.zeros((3, 3))
    hessian = 48*q*q*np.outer(x, x) - 8*q**3*np.eye(3)
    energy = float(np.trace(hessian))
    return q**4, energy, hessian - energy*np.eye(3)


def path_moments(direction, impact, entry, exit_):
    nodes, weights = np.polynomial.legendre.leggauss(12)
    midpoint = (entry + exit_) / 2
    radius = (exit_ - entry) / 2
    moments = np.zeros(2)
    for node, weight in zip(nodes, weights):
        affine = midpoint + radius*node
        _, energy, stress = profile_stress(impact + affine*direction)
        moments += radius*weight*(energy + direction @ stress @ direction)*np.array([1, affine])
    return moments


def local_and_exterior_tests():
    line_count = 0
    for axis in ([1, 0, 0], [1, 1, 0], [1, -2, 3], [-3, 5, 2]):
        n = axis / np.linalg.norm(axis)
        transverse = np.cross(n, [0, 0, 1])
        transverse /= np.linalg.norm(transverse)
        for offset in (0, 0.2, 0.5, 0.85):
            impact = offset * transverse
            length = np.sqrt(1-offset**2)
            assert np.max(np.abs(path_moments(n, impact, -length, length))) < 1e-12
            # Integrated focusing at an interior screen uses (screen-affine).
            until_mid = path_moments(n, impact, -length, 0)
            profile, _, _ = profile_stress(impact)
            assert abs(-until_mid[1] - profile) < 1e-12
            line_count += 1
    _, central_energy, central_stress = profile_stress(np.zeros(3))
    tidal_ratio = (central_energy + np.trace(central_stress))/2  # in 8 pi G units
    off_center = profile_stress(np.array([0.5, 0, 0]))[0]
    assert abs(tidal_ratio - 12) < 1e-12
    assert abs(-off_center/tidal_ratio + 27/1024) < 1e-12
    return {"sampled_complete_lines": line_count, "zero_moments_per_complete_line": 2,
            "central_energy_and_3_stresses": [central_energy, *central_stress.diagonal()],
            "half_radius_profile": off_center, "dimensionless_tidal_center": tidal_ratio,
            "interior_log_area_over_central_tidal_times_length_squared": -off_center/tidal_ratio}


def calculate():
    baseline = json.loads((HERE.parent / "1882/results.json").read_bytes())
    prep = baseline["preparation"]
    contrast = Fraction(prep["hot_population"]) - Fraction(prep["cold_population"])
    gap = baseline["equation_of_state"]["gap"]
    assert abs(float(contrast)*gap - baseline["actual_gate"]["1.0"]["cold_energy_gain"]) < 1e-11
    responses = local_and_exterior_tests()
    amplitude = 1e-4 * float(contrast)  # illustrative 8 pi G alpha F_0 times receipt contrast
    return {"stationary_frequency": frequency_response(), "compact_receipt": responses,
            "exchange_vs_idle_matched_tag_double_difference": {
                "record_population_contrast": str(contrast), "example_8piG_alpha_F0": 1e-4,
                "central_log_area": -amplitude,
                "half_radius_log_area": -amplitude * responses["half_radius_profile"],
                "central_R00_times_L_squared": amplitude * responses["dimensionless_tidal_center"]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    results = calculate()
    payload = json.dumps(results, indent=2, default=float) + "\n"
    output_path = HERE / "independent_results.json"
    if parser.parse_args().check:
        assert json.loads(output_path.read_bytes()) == results
    else:
        output_path.write_text(payload, encoding="utf-8")
    print("1887 independent", hashlib.sha256(payload.encode()).hexdigest()[:12])
