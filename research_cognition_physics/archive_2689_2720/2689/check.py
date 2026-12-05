"""A physical address Bell link controls which of two receivers obtains a prior payload."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

I = np.eye(2, dtype=complex)
X = I[::-1].copy()
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1., -1.])
H = (X + Z) / np.sqrt(2)
S = np.diag([1., 1j])
BELL = I / np.sqrt(2)
PAULIS = (I, X, Z, X @ Z)
BELLS = [BELL @ p.T for p in PAULIS]


def rotation(axis, angle):
    return np.cos(angle) * I - 1j * np.sin(angle) * axis


def link(unitary):
    return BELL @ unitary.T   # A (to Bell test), D (to delivery gate)


def output_for_flag(receipt, program, incoming):
    # New address x, unknown cargo c and arbitrary partner r are a single input.
    return np.einsum("xa,ad,xcr->dcr", receipt.conj(), program, incoming)


def distribution_tensor(output):
    # Native reversible routing, implemented by actual controlled swaps into blank slots.
    # Axes are address D, cargo at source, receiver-0, receiver-1, old partner.
    stock = np.zeros((2, 3, 3, 3, output.shape[-1]), complex)
    stock[:, :2, 2, 2, :] = output
    delivered = stock.copy()
    for address in (0, 1):
        delivered[address] = np.swapaxes(stock[address], 0, address + 1)
    return delivered


def left_probability(u, psi, accept):
    payload = np.array([1, 1j]) / np.sqrt(2)
    incoming = np.einsum("x,c,r->xcr", psi, payload, [1])
    branch = output_for_flag(BELLS[0], link(u), incoming)
    # accept and its orthogonal vector are the physical recombiner before routing.
    opposite = np.array([-accept[1].conj(), accept[0].conj()])
    analyser = np.stack([accept.conj(), opposite.conj()])
    routed = distribution_tensor(np.einsum("ij,jcr->icr", analyser, branch))
    return float(np.linalg.norm(routed[:, 2, :2, 2, :])**2)


def main():
    rng = np.random.default_rng(2689)

    def random_word():
        a, b, c = rng.uniform(-np.pi, np.pi, size=3)
        return rotation(Z, a) @ rotation(X, b) @ rotation(Z, c)

    largest = dict(branch=0.0, lost_payload=0.0, transport=0.0, distance=0.0)
    for _ in range(40):
        u, v, left, right = [random_word() for _ in range(4)]
        incoming = rng.normal(size=(2, 2, 3)) + 1j * rng.normal(size=(2, 2, 3))
        incoming /= np.linalg.norm(incoming)
        prog = link(u)
        changed = right.T @ prog @ left.T    # (right.T tensor left) on A,D
        recovered = right.conj() @ changed @ left.conj()
        largest["transport"] = max(largest["transport"], np.linalg.norm(changed-link(left@u@right)),
                                   np.linalg.norm(recovered-prog))
        total = 0.0
        for i, receipt in enumerate(BELLS):
            got = output_for_flag(receipt, prog, incoming)
            intended = np.einsum("dx,xcr->dcr", u @ PAULIS[i].conj(), incoming) / 2
            total += np.linalg.norm(got)**2
            largest["branch"] = max(largest["branch"], np.linalg.norm(got-intended),
                                    abs(np.linalg.norm(got)**2 - 0.25))
            if i == 0:
                routed = distribution_tensor(got)
                # Extract from the corresponding receiver with its entire old partner.
                left_data = routed[0, 2, :2, 2, :]
                right_data = routed[1, 2, 2, :2, :]
                largest["lost_payload"] = max(largest["lost_payload"],
                                               np.linalg.norm(np.stack([left_data,right_data])-intended))
        assert np.isclose(total, 1)
        _, eigvecs = np.linalg.eig(u.conj().T @ v)
        address = eigvecs[:, 0] + eigvecs[:, 1]
        address /= np.linalg.norm(address)
        ua, va = u @ address, v @ address
        delta = np.outer(ua, ua.conj()) - np.outer(va, va.conj())
        _, basis = np.linalg.eigh(delta)
        actual = left_probability(u, address, basis[:, -1]) - left_probability(v, address, basis[:, -1])
        expected = np.sqrt(max(0., 1 - abs(np.trace(u.conj().T @ v) / 2)**2)) / 4
        largest["distance"] = max(largest["distance"], abs(actual - expected))
    assert max(largest.values()) < 1e-11
    ab = H @ S @ X @ S.conj().T @ H
    ba = S @ H @ X @ H @ S.conj().T
    order = [left_probability(w, I[:, 0], I[:, 0]) for w in (ab, ba)]
    assert np.allclose(order, [0., 0.25])
    return {"round": 2689, "independent_word_quadruples": 40, "all_four_flags": True,
            "maximum_residuals_rounded_12dp": {k: round(float(v), 12) for k,v in largest.items()},
            "anchored_order_complete_receipt": [round(v, 12) for v in order],
            "each_flag_probability": 0.25}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    got = main()
    dest = Path(__file__).with_name("results.json")
    if checking:
        assert json.loads(dest.read_text(encoding="utf-8")) == got
    else:
        dest.write_text(json.dumps(got, indent=2) + "\n", encoding="utf-8")
    print("2689 verified", hashlib.sha256(dest.read_bytes()).hexdigest()[:12])
