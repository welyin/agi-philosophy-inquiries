"""Endpoint spurion and improved stress at finite, independent spacelike momentum."""

import argparse
import json
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).with_name("independent_results.json")
METRIC = np.diag([-1., 1., 1., 1.])
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
CHARGE = np.diag([2 / 3, -1 / 3])


def spurion(direction, angle):
    generator = np.einsum("a,aij->ij", direction, PAULI)
    field = np.cos(angle) * np.eye(2) + 1j * np.sin(angle) * generator
    return np.trace(CHARGE @ field @ CHARGE @ field.conj().T - CHARGE @ CHARGE).real


def breit_matrix(mass, q, xi, derivative_improvement=0):
    energy = np.sqrt(mass ** 2 + q ** 2 / 4)
    initial = np.array([energy, 0., 0., -q / 2])
    final = np.array([energy, 0., 0., q / 2])
    transfer = final - initial
    product = final @ METRIC @ initial
    q2 = transfer @ METRIC @ transfer
    structure = np.outer(transfer, transfer) - METRIC * q2
    source = (np.outer(initial, final) + np.outer(final, initial) -
              METRIC * (product + mass ** 2) + (2 * xi + 2 * derivative_improvement * product) * structure)
    assert np.allclose(transfer @ METRIC @ source, 0)
    return source


def compute():
    tests = 0
    for direction in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1 / 3, 2 / 3, 2 / 3]):
        for angle in (-1.2, -0.4, 0.2, 0.8):
            expected = -(1 - direction[2] ** 2) * np.sin(angle) ** 2
            assert np.isclose(spurion(direction, angle), expected)
            tests += 1
    q, mass, xi = 20., 140., 1 / 6
    delta = breit_matrix(mass, q, xi) - breit_matrix(mass, q, 0)
    assert np.allclose(np.diag(delta), q ** 2 / 3 * np.array([1., -1., -1., 0.]))
    assert np.allclose(breit_matrix(mass, 0, xi), breit_matrix(mass, 0, 0))
    assert np.isclose(breit_matrix(mass, 0, xi)[0, 0], 2 * mass ** 2)
    q_chiral, a = 100., 1 / 1000 ** 2
    derivative_only = breit_matrix(0, q_chiral, 0, a) - breit_matrix(0, q_chiral, 0)
    delta_d = 2 * derivative_only[0, 0] / q_chiral ** 2
    assert np.isclose(delta_d, -2 * a * q_chiral ** 2)

    pion_splitting = 139.57039 ** 2 - 134.9768 ** 2
    conversion = {"central": 0.78, "stat": 0.01, "syst_down": 0.11, "syst_up": 0.08}
    return {"trace_checks": tests, "xi_difference": xi, "delta_local_D": 4 * xi,
            "delta_T_contravariant_at_Q20MeV_diagonal_MeV2": np.round(np.diag(delta), 8).tolist(),
            "delta_charged_mass_squared_at_R100MeV2": round(100 * xi, 8),
            "edge_local_curvature_delta_D_at_Q100MeV": round(float(delta_d), 8),
            "PDG_pion_experimental_mass_squared_difference_MeV2": round(pion_splitting, 5),
            "MILC_Dashen_difference_KEM_minus_piEM_MeV2": {
                key: round(value * pion_splitting, 3) for key, value in conversion.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = compute()
    if args.check:
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != results:
            raise SystemExit("Stored independent results differ")
        print("PASS: endpoint charge, conserved tensor, independent curvature terms and kaon comparison")
    else:
        OUTPUT.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
