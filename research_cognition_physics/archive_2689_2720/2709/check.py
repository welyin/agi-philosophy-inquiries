"""One consumed calibration qubit per exact midpoint and a branched-cover check."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0])
E = np.eye(4, dtype=complex)[:, 0]
P = np.outer(E, E)
LIFT = np.block([[P, np.zeros((4, 4))], [np.zeros((4, 4)), np.eye(4)]])


def gate(q):
    return q[0]*I + 1j*(q[1]*X + q[2]*Y + q[3]*Z)


def ordinary_teleport(chip, cargo):
    # Input is cargo plus its unmeasured old partner, not restricted to a fixed basis.
    bell = I / np.sqrt(2)
    phys_program = bell @ gate(chip).T
    return np.einsum("ir,ia,ab->br", cargo, bell, phys_program)


def generation_chain(theta, phi, depth):
    f = np.array([np.cos(theta)+np.cos(phi), np.sin(theta), np.sin(phi), 0.0])
    state = f / np.linalg.norm(f)
    first_angle = np.arccos(state[0])
    source_success = np.linalg.norm(f)**2 / 4
    all_success = 1.0
    max_residual = 0.0
    cargo = np.array([[0.34j, -0.27], [0.59, 0.63j]])
    cargo /= np.linalg.norm(cargo)
    stages = []
    for j in range(1, depth+1):
        r = np.linalg.norm(f)
        ideal = f / r
        x = float(ideal[0])
        eta = np.array([1, x]) / np.sqrt(1+x*x)
        joint = np.kron(eta, state)
        kept = LIFT @ joint
        rejected = (np.eye(8) - LIFT) @ joint
        assert abs(np.linalg.norm(kept)**2 + np.linalg.norm(rejected)**2 - 1) < 1e-12
        expected_lift = np.concatenate((E, ideal)) / np.sqrt(2)
        max_residual = max(max_residual, np.linalg.norm(kept/np.linalg.norm(kept)-expected_lift))
        # Convert one signed program back to the unknown-amplitude qubit via anchor projection.
        pulled = expected_lift.reshape(2, 4) @ E
        assert np.linalg.norm(pulled / np.linalg.norm(pulled) - eta) < 2e-12
        plus, minus = (kept[:4]+kept[4:])/np.sqrt(2), (kept[:4]-kept[4:])/np.sqrt(2)
        p = np.linalg.norm(plus)**2
        assert abs(p + np.linalg.norm(minus)**2 - np.linalg.norm(kept)**2) < 1e-12
        assert abs(p - x*x*(1+x)/(1+x*x)) < 1e-12
        all_success *= p
        state = plus / np.sqrt(p)
        f[0] += r
        ideal_next = f/np.linalg.norm(f)
        out = ordinary_teleport(state, cargo)
        max_residual = max(max_residual, np.linalg.norm(2*out-gate(ideal_next) @ cargo))
        if j in (1, 2, 4, 8, depth):
            stages.append([j, round(x, 12), round(float(p), 12), round(float(all_success), 12)])
    p_min = np.cos(first_angle)**2*(1+np.cos(first_angle))/(1+np.cos(first_angle)**2)
    bound = np.exp(-2*first_angle**2/p_min)
    assert all_success >= bound and max_residual < 1e-12
    return {"theta":theta, "stages_j_x_success_cascade":stages,
            "first_raw_success":round(float(source_success),12),
            "conditional_depth_independent_lower_bound":round(float(bound),12),
            "with_final_Bell_delivery_all_launches":round(float(source_success*all_success/4),12),
            "max_joint_error_12dp":round(float(max_residual),12)}


def winding(phi, level):
    # At z*=pi+i arcosh(sec phi) do NOT subtract nearly identical floating point numbers.
    # The exact translated expression remains stable at the very small radii needed on deep covers.
    d, c = np.sin(phi), np.cos(phi)
    turns = 2**(level-1)
    angle = np.linspace(0, 2*np.pi*turns, 128*turns+1)
    dz = 1e-165 * np.exp(1j*angle)
    increment = 2*np.sin(dz/2)**2 + 1j*d*np.sin(dz)
    a = c - 1/c + increment/c
    radicand = 2*increment
    for prior in range(1, level):
        root = np.sqrt(np.abs(radicand)) * np.exp(0.5j*np.unwrap(np.angle(radicand)))
        a = a + root
        radicand = 2*root*a
    phase = np.unwrap(np.angle(radicand))
    count = (phase[-1]-phase[0]) / (2*np.pi)
    assert abs(count-1) < 1e-9
    return {"level":level, "base_turns":turns, "winding_on_preceding_cover":round(float(count),8)}


def run():
    phi = 0.31
    assert np.linalg.norm(LIFT.conj().T@LIFT-LIFT) < 1e-12
    return {"round":2709, "known_axis_angle":phi,
            "chains":[generation_chain(t,phi,12) for t in (-0.28,0.0,0.24)],
            "local_winding":[winding(phi,j) for j in range(1,6)]}


if __name__ == "__main__":
    data = run()
    path = Path(__file__).with_name("results.json")
    if "--check" in sys.argv:
        assert data == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(data, indent=2)+"\n",encoding="utf-8")
    print("2709 PASS",hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:12])
