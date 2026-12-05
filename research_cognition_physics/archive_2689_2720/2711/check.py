"""Check the destructive signed comparator on unfamiliar SU(2) handoffs."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
ID = np.eye(2, dtype=complex)
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
J = np.array([[0, -1], [1, 0]])
PHI = ID.reshape(-1) / np.sqrt(2)
PERP = np.array([0., 1., 0., 0.])
Z = np.diag([1, 1, -1, -1])


def proj(vector):
    return np.outer(vector, vector.conj())


def size(matrix):
    return float(np.max(np.abs(matrix)))


def gate(q):
    return q[0] * ID + 1j * np.tensordot(q[1:], PAULI, axes=1)


def choi(unitary):
    return np.kron(ID, unitary) @ PHI


def dilation(b):
    zero = np.zeros((2, 2))
    return np.block([[zero, b.conj().T], [b, zero]])


def exterior_circuit():
    pairs = list(itertools.combinations(range(4), 2))
    exterior = np.zeros((6, 16))
    decode = np.zeros((8, 6), dtype=complex)
    for col, (i, k) in enumerate(pairs):
        exterior[col, 4 * i + k] = 1 / np.sqrt(2)
        exterior[col, 4 * k + i] = -1 / np.sqrt(2)
        if (i, k) in ((0, 1), (2, 3)):
            sign = 1 if i == 0 else -1
            decode[:4, col] = (PHI + sign * PERP) / np.sqrt(2)
        else:
            decode[4:, col] = np.kron(ID[:, i], J.T[:, k - 2])
    assert size(decode.conj().T @ decode - np.eye(6)) < 1e-14
    return exterior, decode


def main():
    config = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(config["seed"])
    exterior, decode = exterior_circuit()
    max_errors = {}
    sample = {}
    count = 0

    def check(name, err):
        max_errors[name] = max(max_errors.get(name, 0.), size(err))

    for _ in range(config["pairs"]):
        axes = rng.normal(size=(2, 3))
        axes /= np.linalg.norm(axes, axis=1)[:, None]
        angle = rng.uniform(0.015, 0.38, size=2)
        endpoints = np.column_stack([np.cos(angle), np.sin(angle)[:, None] * axes])
        u, v = map(gate, endpoints)
        for t in config["weights"]:
            b = (1 - t) * u + t * v
            s = np.sqrt(np.trace(b.conj().T @ b).real / 2)
            m = b / s
            x = np.trace(m).real / 2
            h = dilation(b)
            check("raw_lcu_block", h - ((1 - t) * dilation(u) + t * dilation(v)))
            check("two_point_spectrum", h @ h - s * s * np.eye(4))
            eig, basis = np.linalg.eigh(h)
            sign = (basis * np.sign(eig)) @ basis.conj().T
            plus = (np.eye(4) + sign) / 2
            minus = np.eye(4) - plus
            check("raw_effect_equals_unsharp", (np.eye(4) + h) / 2 - (np.eye(4) + s * sign) / 2)
            check("remote_minus_corrects", Z @ minus.T @ Z - plus.T)
            token = np.concatenate([PHI, choi(m)]) / np.sqrt(2)
            input_branch = np.concatenate([PHI, np.zeros(4)])
            for p, fix in ((plus, np.eye(4)), (minus, Z)):
                post = np.kron(fix @ p, ID) @ input_branch
                # The Lüders circuit orders path, payload, spectator.
                expected = token.reshape(2, 2, 2).swapaxes(1, 2).reshape(8)
                check("luders_both_flags", post - expected / np.sqrt(2))
            # Unknown, possibly anisotropic efficiencies within exactly the same positive plane.
            eps = rng.uniform(0.05, 0.99, size=2)
            rotation, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
            positive_basis = basis[:, eig > 0] @ rotation
            click = (positive_basis * eps) @ positive_basis.conj().T
            unreported_remote = click.T / 4
            wedged = exterior @ np.kron(unreported_remote, unreported_remote) @ exterior.T
            check("anisotropic_single_click", decode @ wedged @ decode.conj().T - eps.prod() * proj(token) / 16)
            for nu in config["visibilities"]:
                corrected_remote = (np.eye(4) + nu * sign.T) / 4
                wedge = exterior @ np.kron(corrected_remote, corrected_remote) @ exterior.T
                p = np.trace(wedge).real
                output = decode @ wedge @ decode.conj().T / p
                fidelity = np.vdot(token, output @ token).real
                check("wedge_success_all_visibilities", p - (3 - nu * nu) / 8)
                check("wedge_token_fidelity", fidelity - (1 + nu) ** 2 / (2 * (3 - nu * nu)))
                sample[str(nu)] = [round(float(p), 10), round(float(fidelity), 10)]
                if nu != 1:
                    continue
                check("exact_control_history", output - proj(token))
                matches_identity = token.reshape(2, 4) @ PHI.conj()
                check("scale_token", matches_identity - np.array([1., x]) / np.sqrt(2))
                twice = token.reshape(2, 4).sum(axis=0) / np.sqrt(2)
                second_gate = (ID + m) / np.sqrt(2 + 2 * x)
                check("second_midpoint_choi", twice - np.sqrt((1 + x) / 2) * choi(second_gate))
                # Contract neutral Bell projection on the two inputs, with a kept qutrit partner.
                data = rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3))
                data /= np.linalg.norm(data)
                after = twice.reshape(2, 2).T @ data / np.sqrt(2)
                check("second_cargo_partner", after - np.sqrt((1 + x) / 2) * second_gate @ data / 2)
                controlled = np.block([[ID, np.zeros((2, 2))], [np.zeros((2, 2)), m]])
                program = np.zeros((2, 2, 2, 2), dtype=complex)
                for a in range(2):
                    program[a, :, a, :] = token.reshape(2, 2, 2)[a]
                data4 = rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3))
                data4 /= np.linalg.norm(data4)
                routed = program.reshape(4, 4).T @ data4 / 2
                check("controlled_cargo_partner", routed - controlled @ data4 / 4)
            count += 1
    assert max(max_errors.values()) < 2e-12, max_errors
    return {
        "round": 2711, "cases": count, "pairs": config["pairs"], "weights": config["weights"],
        "accepted_numeric_bounds": {key: "<2e-12" for key in sorted(max_errors)},
        "visibility_to_wedge_probability_and_fidelity": sample,
        "raw_success_controlled_handoff": "1/64", "expected_destructive_queries_to_prepare_token": 8,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = json.dumps(main(), ensure_ascii=False, indent=2) + "\n"
    target = ROOT / "results.json"
    if args.check:
        assert target.read_text(encoding="utf-8") == result
    else:
        target.write_text(result, encoding="utf-8")
    print(hashlib.sha256(result.encode()).hexdigest()[:12])
