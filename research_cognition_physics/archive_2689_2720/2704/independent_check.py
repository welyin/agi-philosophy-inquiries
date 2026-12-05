"""Compare two first-contact instruments through actual Bell contractions at the next station."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
BELL = I / np.sqrt(2)
SINGLET = np.array([[0, 1], [-1, 0]]) / np.sqrt(2)


def rot(axis, angle):
    return np.cos(angle) * I + 1j * np.sin(angle) * axis


def token(gate):
    return (BELL @ gate.T).reshape(4)


def projective_states(a):
    p = np.outer(a, a.conj())
    q = np.eye(4) - p
    return [(2 * q + p) / np.sqrt(5), (q + 2 * p) / np.sqrt(5)]


def teleport_pair(program, comparison):
    # The two active-half and address-half Bell contractions pay their full neutral-flag cost.
    return np.einsum("ij,ia,jc,ab,cd->bd", SINGLET, BELL, BELL,
                     program.reshape(2, 2), comparison.reshape(2, 2))


def clicks(program, comparison):
    output = teleport_pair(program, comparison).reshape(4)
    receipt = 0.0
    for axis in (X, Y, Z):
        plus, minus = (I + axis) / 2, (I - axis) / 2
        opposite = np.kron(plus, minus) + np.kron(minus, plus)
        receipt += np.vdot(output, opposite @ output).real / 3
    return receipt


def program_and_cargo_with_partners(branch, alternate):
    # Program may be coherent with its original reference; cargo has its own old partner.
    source = np.column_stack((token(rot(Z, 0.26)), 1j * token(rot(X, -0.19)))) / np.sqrt(2)
    cargo = np.array([[0.31, 0.37j], [-0.48j, 0.6]], dtype=complex)
    cargo /= np.linalg.norm(cargo)
    input_branch = branch @ source
    # First input of Bell projection is cargo, second is input half of the surviving program.
    delivered = np.einsum("ir,ia,abf->brf", cargo, BELL, input_branch.reshape(2, 2, 2))
    kicked = alternate @ source
    delivered_kick = np.einsum("ir,ia,abf->brf", cargo, BELL, kicked.reshape(2, 2, 2))
    rotated = np.einsum("sb,brf->srf", rot(X, 0.33), delivered)
    assert np.linalg.norm(rotated - delivered_kick) < 1e-12
    return float(np.linalg.norm(np.outer(delivered.reshape(-1), delivered.reshape(-1).conj())
                                - np.outer(rotated.reshape(-1), rotated.reshape(-1).conj()), ord="nuc") / 2)


def run():
    g = rot(Z, 0.27)
    u, a, d = token(g), token(I), token(rot(Z, -0.11))
    klist = projective_states(a)
    postkick = np.kron(I, rot(X, 0.33))
    summary = []
    fidelity = 0.0
    t = abs(np.vdot(a, u)) ** 2
    for index, k in enumerate(klist):
        changed = postkick @ k
        assert np.linalg.norm(k.conj().T @ k - changed.conj().T @ changed) < 1e-12
        post = k @ u
        prob = np.vdot(post, post).real
        fidelity += abs(np.vdot(u, post)) ** 2
        actual, kicked = clicks(post, d), clicks(changed @ u, d)
        inner = abs(np.vdot(d, post)) ** 2
        assert abs(actual - (prob + 2 * inner) / 48) < 1e-13
        assert abs((actual - kicked) - inner * np.sin(0.33) ** 2 / 24) < 1e-13
        assert actual - kicked > 1e-4
        partner_gap = program_and_cargo_with_partners(k, changed)
        assert partner_gap > 0.0001
        summary.append({"r":index, "first_probability":round(float(prob), 12),
                        "joint_without_kick":round(float(actual), 12),
                        "joint_after_kick":round(float(kicked), 12),
                        "single_teleport_event_old_partners_trace_distance":round(partner_gap, 12)})
    disturbance = t * (1 - t) * (2 - 2 * 4 / 5)
    assert abs(1 - fidelity - disturbance) < 1e-13
    return {"round": 2704, "independent": True, "records": summary,
            "same_first_effect_operator_error_12dp": 0,
            "unconditional_original_program_fidelity_loss":round(float(1 - fidelity), 12),
            "history": "Same first effects on arbitrary entangled programs; a physical left rotation after first readout changes later receipts."}


if __name__ == "__main__":
    result = run()
    f = Path(__file__).with_name("independent_results.json")
    if "--check" in sys.argv:
        assert result == json.loads(f.read_text(encoding="utf-8"))
    else:
        f.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("2704 independent PASS", hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
