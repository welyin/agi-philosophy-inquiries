"""Two local orbital readouts and retained spin. Run with --check to compare."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
SINGLET = np.array([0, 1, -1, 0], dtype=complex) / np.sqrt(2)


def moment(state, op):
    return float(np.vdot(state, op @ state).real)


def cap_mesh(c):
    x, weights = np.polynomial.legendre.leggauss(12)
    for z, dz in zip((1 + c + (1 - c) * x) / 2, weights / 2):
        for phi in np.arange(24) * (2 * np.pi / 24):
            radius = np.sqrt(1 - z * z)
            yield np.array([radius * np.cos(phi), radius * np.sin(phi), z]), dz / 24


def round_numbers(value):
    if isinstance(value, dict):
        return {k: round_numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [round_numbers(x) for x in value]
    if isinstance(value, (int, str)):
        return value
    return 0.0 if abs(value) < 1e-12 else round(float(value), 11)


def calculate(data):
    c, ps = data["cap_cosine"], data["s_wave_weight"]
    pp = 1 - ps
    a = np.sqrt(ps)
    b = np.sqrt(pp) * np.exp(1j * np.pi * data["relative_phase_pi"])
    alpha = 2 * (a.conjugate() * b).real
    beta = 2 * (a.conjugate() * b).imag
    z = PAULI[2]
    triple = np.kron(PAULI[0], PAULI[1]) - np.kron(PAULI[1], PAULI[0])
    signed_pairs = []
    for sign in [1, -1]:
        pair = np.kron(a * I + sign * b * z, I) @ SINGLET
        assert abs(np.vdot(pair, pair) - 1) < 1e-13
        signed_pairs.append([moment(pair, np.kron(z, I)), moment(pair, np.kron(I, z)), moment(pair, triple)])
    assert np.allclose(signed_pairs[0], [alpha, -alpha, -2 * beta])
    assert np.allclose(signed_pairs[1], [-alpha, alpha, 2 * beta])
    probs = np.zeros((2, 2))
    corrected = 0.0
    direction_moment = np.zeros((3, 3))
    for n, weight in cap_mesh(c):
        sz = np.einsum("a,aij->ij", n, PAULI)
        direction_moment += weight * np.outer(n, n)
        branches = [a * I + b * sz, a * I - b * sz]
        for x in range(2):
            for y in range(2):
                k = (branches[0] + (-1) ** (x + y) * branches[1]) / np.sqrt(8)
                probs[x, y] += weight * np.vdot(k, k).real / 2
                fix = I if x == y else z
                corrected += weight * abs(np.trace(fix @ k) / 2) ** 2
    lam = (1 + c + c * c) / 3
    assert np.allclose(direction_moment, np.diag([(1 - lam) / 2] * 2 + [lam]))
    assert np.allclose(probs, [[ps/2, pp/2], [pp/2, ps/2]])
    assert abs(corrected - (ps + pp * lam)) < 1e-13
    num, den = data["weak_split_success"]
    coefficient = (num / den) * (1 - c)
    return round_numbers({
        "round": 2538,
        "normalized_amplitudes_real_imag": [[float(a), 0], [b.real, b.imag]],
        "spin_z_and_cross_z_on_plus_direction_original_then_mirror": signed_pairs,
        "two_port_flags_given_two_body_and_cap": probs.tolist(),
        "best_odd_branch_entanglement_fidelity": lam,
        "centered_aperture_Pauli_weights_xyz": np.diag(direction_moment).tolist(),
        "best_per_flag_entanglement_fidelity": corrected,
        "fully_resolved_unsigned_direction_and_flag_fidelity": 1,
        "best_signed_z_only_entanglement_fidelity": (1 + np.sqrt(1 - alpha*alpha)) / 2,
        "weak_split_times_cap_times_s_or_p_multiply_by_unmeasured_branching": [coefficient * ps, coefficient * pp],
        "if_scalar_signed_path_is_logged_each_local_joint_flag_probability": 0.25
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8-sig"))
    result = calculate(data)
    encoded = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode()
    path = HERE / "results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8-sig")) != result:
            raise SystemExit("2538 mismatch")
    else:
        path.write_bytes(encoded)
    print("2538", hashlib.sha256(encoded).hexdigest()[:12])


if __name__ == "__main__":
    main()
