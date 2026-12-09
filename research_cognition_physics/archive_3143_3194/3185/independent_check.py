"""Independent current-exchange and chiral anomaly checks on the five-site graph."""

import argparse
import json
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).with_name("independent_results.json")
EDGES = ((0, 3), (1, 3), (0, 4), (1, 4), (2, 3))
ODD = np.array([1., -1., 0., 0., 0.])


def gauge_matrix(leaf_amplitude):
    incidence = np.zeros((len(EDGES), 5))
    for index, (source, target) in enumerate(EDGES):
        amplitude = leaf_amplitude if index == 4 else 1.0
        incidence[index, source] = amplitude
        incidence[index, target] = -amplitude
    return incidence.T @ incidence


def projected_exchange(matrix, source, transfer_squared):
    assert abs(sum(source)) < 1e-10
    # The last term fixes the uniform zero-mode response on the neutral subspace.
    inverse_on_neutral = np.linalg.solve(
        matrix + transfer_squared * np.eye(5) + np.ones((5, 5)) / 5, source)
    return source @ inverse_on_neutral


def measure(matter_leaf, gauge_leaf, phase):
    matrix = np.array([[1, 1, matter_leaf], [1, np.exp(1j * phase), 0]], dtype=complex)
    _, _, modes = np.linalg.svd(matrix, full_matrices=True)
    zero_mode = modes.conj().T[:, -1]
    assert np.linalg.norm(matrix @ zero_mode) < 1e-12
    density = abs(zero_mode) ** 2
    source = np.array([density[0], density[1], density[2] - 1, 0, 0])
    laplacian = gauge_matrix(gauge_leaf)
    assert np.allclose(laplacian @ ODD, 2 * ODD)
    eigenvalues = np.linalg.eigvalsh(laplacian)
    assert abs(eigenvalues[0]) < 1e-12 and eigenvalues[1] > 0
    controls = {}
    for p2 in [0, 0.01, 0.25, 1.0]:
        c_plus = projected_exchange(laplacian, source, p2)
        c_minus = projected_exchange(laplacian, ODD, p2)
        assert np.isclose(c_minus, 2 / (2 + p2))
        controls[str(p2)] = round(float(c_plus / c_minus), 10)
    analytic = density[0] ** 2 * (2 + 4 / gauge_leaf ** 2)
    assert np.isclose(controls["0"], analytic)
    if gauge_leaf == matter_leaf:
        assert np.isclose(controls["0"], (1 - density[2] ** 2) / 2)
    return {"leaf_probability": round(float(density[2]), 10),
            "gauge_gap_squared": round(float(eigenvalues[1]), 10),
            "ratio_at_spacelike_Q2_in_common_units": controls}


def compute():
    matched = {}
    for leaf in [0.25, 0.5, 1, 2, 4]:
        positive = measure(leaf, leaf, np.pi / 2)
        assert positive == measure(leaf, leaf, -np.pi / 2)
        matched[str(leaf)] = positive
    distinct = measure(1, 2, np.pi / 2)
    assert distinct["ratio_at_spacelike_Q2_in_common_units"]["0"] == 0.1875
    site_indices = np.array([1, 1, 0, -1, -1])  # Includes right partner at E2.
    charge = 3
    return {"matched_links": matched,
            "distinct_leaf_stiffness_same_matter_and_odd_pole": distinct,
            "ordered_sites": ["E0", "E1", "E2", "O0", "O1"],
            "site_U1_cubic_anomaly_with_partner": (site_indices * charge ** 3).tolist(),
            "site_mixed_gravity_anomaly_with_partner": (site_indices * charge).tolist(),
            "site_U1_cubic_anomaly_with_full_mirrors": (site_indices - site_indices).tolist(),
            "diagonal_U1_cubic_anomaly_without_partner": charge ** 3}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = compute()
    if args.check:
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != results:
            raise SystemExit("Stored independent results differ")
        print("PASS: five matched branches, conjugate transport, distinct stiffness and site anomalies")
    else:
        OUTPUT.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
