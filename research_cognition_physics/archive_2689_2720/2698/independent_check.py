"""Propagate nested approximate meetings including all old and new auxiliary rows."""
import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


I = np.eye(2, dtype=complex)
X = I[::-1]
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1., -1.])
H = np.array([[1, 1], [1, -1]], complex)/np.sqrt(2)
H4 = np.kron(H, H)


@dataclass
class Circuit:
    size: int
    apply: object


def original(matrix):
    return Circuit(2, lambda cols, inverse: (matrix.conj().T if inverse else matrix) @ cols)


def mix(work, gate):
    return np.einsum("ij,jak->iak", gate, work)


def weighted(first, right, t):
    # right is an original one-bit source, idle on the child's entire workspace.
    amplitudes = np.array([[np.sqrt(1-t), -np.sqrt(t)], [np.sqrt(t), np.sqrt(1-t)]])
    def apply(cols, inverse):
        work = mix(cols.reshape(2, first.size, -1), amplitudes)
        work[0] = first.apply(work[0], inverse)
        blocks = work[1].reshape(-1, 2, cols.shape[-1])
        blocks[:] = np.einsum("ij,ajk->aik", right.conj().T if inverse else right, blocks)
        return mix(work, amplitudes.T).reshape(-1, cols.shape[-1])
    return Circuit(2*first.size, apply)


def all_ready_phase(cols):
    out = cols.copy()
    out[:2] *= -1
    return out


def amplify(current):
    def signal(cols, inverse):
        work = mix(cols.reshape(4, current.size, -1), H4)
        return np.stack([current.apply(part, inverse) for part in work]).reshape(-1, cols.shape[-1])
    def apply(cols, inverse):
        out = signal(cols, inverse)
        out = signal(all_ready_phase(out), not inverse)
        return -signal(all_ready_phase(out), inverse)
    return Circuit(4*current.size, apply)


def magnitude(q):
    return float(np.linalg.norm(q) / np.sqrt(2))


def clean_columns(circuit, inverse):
    cols = np.zeros((circuit.size, 2), dtype=complex)
    cols[:2] = I
    return circuit.apply(cols, inverse)


def gain(x, depth):
    for unused in range(depth):
        x = (3*x-x**3)/2
    return x


def opnorm(m):
    return float(np.linalg.norm(m, ord=2))


def check():
    # Three mutually noncommuting, phase-matched sources. Both child and
    # root are used coherently; no intermediate acceptance measurement.
    u, v, w = [np.cos(a)*I+1j*np.sin(a)*pauli for a, pauli in
               zip((.71, -.64, .47), (X,Y,Z))]
    t1, t2 = .43, .57
    b = (1-t1)*u+t1*v
    m1 = b / magnitude(b)
    x = (1-t2)*m1+t2*w
    m2 = x / magnitude(x)
    outputs = []
    for child_steps in (0, 1, 2):
        child = weighted(original(u), v, t1)
        for i in range(child_steps):
            child = amplify(child)
        child_scalar = gain(magnitude(b), child_steps)
        biased = (1-t2)*child_scalar*m1+t2*w
        actual_direction = biased / magnitude(biased)
        assert opnorm(actual_direction-m2) > 1e-10
        for parent_steps in (0, 1, 2):
            root = weighted(child, w, t2)
            for i in range(parent_steps):
                root = amplify(root)
            amp = gain(magnitude(biased), parent_steps)
            fwd = clean_columns(root, False)
            rev = clean_columns(root, True)
            np.testing.assert_allclose(fwd[:2], amp*actual_direction, atol=3e-13)
            np.testing.assert_allclose(rev[:2], amp*actual_direction.conj().T, atol=3e-13)
            np.testing.assert_allclose(root.apply(fwd, True)[:2], I, atol=3e-13)
            back = root.apply(fwd, True)
            np.testing.assert_allclose(back[2:], 0, atol=3e-13)
            np.testing.assert_allclose(fwd[2:].conj().T@fwd[2:], (1-amp**2)*I, atol=3e-13)
            target = np.zeros_like(fwd)
            target[:2] = m2
            predicted = np.sqrt(max(0, 2-2*amp*np.trace(m2.conj().T@actual_direction).real/2))
            err = opnorm(fwd-target)
            np.testing.assert_allclose(err, predicted, atol=1e-11)
            # Clean-channel control: compare actual and predicted amplitude
            # after the unrotated reference path is interfered with a real branch.
            partner = np.array([[1,-.4j,1j],[.31j,-2,.59]], complex)
            partner /= np.linalg.norm(partner)
            bypass = np.zeros_like(fwd)
            bypass[:2] = I
            interfered = (bypass+fwd) @ partner / 2
            plus = float(np.linalg.norm(interfered)**2)
            direct = (1+amp*np.vdot(partner,actual_direction@partner).real)/2
            np.testing.assert_allclose(plus, direct, atol=3e-13)
            outputs.append({"child_iterations": child_steps, "parent_iterations": parent_steps,
                            "dimension_with_all_helpers": root.size, "clean_amplitude": round(amp,10),
                            "full_isometry_error": round(err,10),
                            "residual_direction_error": round(opnorm(actual_direction-m2),10),
                            "held_out_control_plus": round(plus,10)})
    return {"round":2698, "panels": outputs, "includes_inverse_on_all_rows": True}


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    results=check()
    path=Path(__file__).with_name("independent_results.json")
    if p.parse_args().check:
        assert results==json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
    print("2698 independent PASS",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
