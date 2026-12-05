"""Round 2355. Environment-assisted recovery with physical real rotations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def compute():
    identity = np.eye(3)
    phi = (1 + np.sqrt(5)) / 2
    axes = np.array([[0, 1, phi], [0, 1, -phi], [1, phi, 0], [1, -phi, 0],
                     [phi, 0, 1], [-phi, 0, 1]]) / np.sqrt(1 + phi**2)
    rotations = [identity] + [2 * np.outer(v, v) - identity for v in axes]
    weights = [0.25] + [0.125] * 6
    basis = [identity / np.sqrt(3), np.diag([1, -1, 0]) / np.sqrt(2),
             np.diag([1, 1, -2]) / np.sqrt(6)]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        matrix = np.zeros((3, 3))
        matrix[a, b] = matrix[b, a] = 1 / np.sqrt(2)
        basis.append(matrix)
    scale = np.array([1] + [np.sqrt(2 / 5)] * 5)
    kraus = scale[:, None, None] * np.array(basis)
    mixing = np.array([[np.sqrt(w) * np.trace(matrix @ rot) / s
                        for s, matrix in zip(scale, basis)] for rot, w in zip(rotations, weights)])
    assert np.allclose(mixing.T @ mixing, np.eye(6))
    for rot, w, row in zip(rotations, weights, mixing):
        assert np.allclose(row @ kraus.reshape(6, 9), np.sqrt(w) * rot.ravel())
        assert np.isclose(np.linalg.det(rot), 1)
    for sample in identity.reshape(1, 3, 3).tolist() + list(np.eye(9).reshape(9, 3, 3)):
        sample = np.array(sample)
        target = (np.trace(sample) * identity + sample + sample.T) / 5
        assert np.allclose(sum(w * r @ sample @ r.T for w, r in zip(weights, rotations)), target)

    q_axes = np.array([np.sqrt(3 / 2) * (np.outer(v, v) - identity / 3) for v in axes])
    five_coordinates = np.einsum("iab,jab->ij", q_axes, np.array(basis[1:]))
    assert np.allclose(five_coordinates.T @ five_coordinates, 6 * np.eye(5) / 5)
    overlaps = [(np.trace(rot.T @ state) ** 2) / 3 for rot, state in zip(rotations[1:], q_axes)]
    assert np.allclose(overlaps, 8 / 9)

    fidelities = {}
    for visibility in [0.0, 0.5, 1.0]:
        fidelity = 0.0
        for rot, row in zip(rotations, mixing):
            trace_scalar = row[0] * np.trace(rot.T @ kraus[0]) / 3
            trace_tensor = sum(row[i] * np.trace(rot.T @ kraus[i]) / 3 for i in range(1, 6))
            fidelity += trace_scalar**2 + trace_tensor**2 + 2 * visibility * trace_scalar * trace_tensor
        assert np.isclose(fidelity, (23 + 4 * visibility) / 27)
        fidelities[str(visibility)] = round(fidelity, 12)
    return {"round": 2355, "coherent_environment_povm_outcomes": len(weights),
            "random_rotation_weights": weights, "coherent_perfect_partner_recovery": True,
            "dephased_spin2_optimal_SO3_entanglement_fidelity": "8/9",
            "dephased_complete_optimal_SO3_entanglement_fidelity": "25/27",
            "fixed_seven_readout_fidelities_at_sector_visibilities": fidelities,
            "separated_fidelities_are_model_predictions": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = (json.dumps(compute(), indent=2, allow_nan=False) + "\n").encode("utf-8")
    path = Path(__file__).with_name("independent_results.json")
    if check:
        if path.read_bytes() != result:
            raise SystemExit("2355 independent result mismatch")
    else:
        with path.open("xb") as stream:
            stream.write(result)
    print("2355 independent", sha256(result).hexdigest()[:12])
