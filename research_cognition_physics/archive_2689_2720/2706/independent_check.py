"""Repeat the analytic-zero test on oblique axes and realize the relative-word clock alternative."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)


def ordinary_gate(axis, angle):
    return np.cos(angle) * I + 1j * np.sin(angle) * axis


def principal_half_clock(w):
    # Simulator for the EXTRA physical service applied to the relative composite word.
    _, basis = np.linalg.eigh((w - w.conj().T) / (2j))
    phases = np.angle(np.diag(basis.conj().T @ w @ basis))
    return basis @ np.diag(np.exp(0.5j * phases)) @ basis.conj().T


def normalize(matrix):
    return matrix / np.sqrt(np.trace(matrix.conj().T @ matrix).real / 2)


def selector(weights, gates):
    """Build the full ancilla, coherent SELECT, unpreparation and then take the success rows."""
    vector = np.sqrt(np.asarray(weights))
    dimension = len(vector)
    diff = np.eye(dimension)[:, 0] - vector
    prep = np.eye(dimension) - 2 * np.outer(diff, diff) / np.dot(diff, diff)
    start = np.kron(prep, I)
    sel = np.zeros_like(start)
    for i, gate in enumerate(gates):
        sel[2*i:2*i+2, 2*i:2*i+2] = gate
    return (start.conj().T @ sel @ start)[:2, :2]


def complex_circle(k, phi):
    c, t = np.cos(phi), np.sin(phi) * k
    R = np.hypot(c, t)
    center = np.arctan2(t, c) + np.pi + 1j * np.arccosh(1 / R)
    radius = min(0.04, center.imag / 3)

    def discriminant(z):
        return 2 * (1 + c*np.cos(z) + t*np.sin(z))

    values = discriminant(center + radius*np.exp(1j*np.linspace(0, 2*np.pi, 257)))
    total_angle = np.angle(values[1:] / values[:-1]).sum()
    derivative = 2 * (-c * np.sin(center) + t * np.cos(center))
    assert abs(discriminant(center)) < 2e-14 and abs(derivative) > 0.02
    assert abs(total_angle / (2*np.pi) - 1) < 1e-8
    return center, abs(derivative)


def experiment():
    partner = np.array([0.1, 0.45j, 0.23, -0.78j])
    partner /= np.linalg.norm(partner)
    cases, errors, successes = [], [], []
    for phi in (0.17, 0.32):
        for k in (-0.81, -0.22, 0.0, 0.49, 0.97):
            axis = k * X + np.sqrt(1-k*k) * Y
            v = ordinary_gate(axis, phi)
            zero, slope = complex_circle(k, phi)
            cases.append({"axis_cosine": k, "known_angle": phi, "zero_imag": round(float(zero.imag), 9),
                          "abs_first_derivative": round(float(slope), 9), "sampled_winding": 1})
            for theta in (-0.24, 0.0, 0.19, 0.30):
                u = ordinary_gate(X, theta)
                w = u.conj().T @ v
                half = principal_half_clock(w)
                errors.append(np.linalg.norm(half @ half - w))
                middle = u @ half
                target = normalize(I + normalize(u + v))
                errors.append(np.linalg.norm(middle - normalize(u + v)))
                block = selector([0.5, 0.5], [I, middle])
                success = np.linalg.norm(np.kron(block, I) @ partner) ** 2
                successes.append(success)
                errors.append(np.linalg.norm(np.kron(block / np.sqrt(success) - target, I) @ partner))
                # Independent real-Choi identity used in the zero argument.
                a = np.cos(theta) + np.cos(phi)
                b = np.sin(theta) + k * np.sin(phi)
                d = np.sqrt(1-k*k) * np.sin(phi)
                r2 = 2*(1 + np.cos(theta)*np.cos(phi) + k*np.sin(theta)*np.sin(phi))
                z = np.array([np.sqrt(r2) + a, b, d])
                density = np.outer(z, z) / (z @ z)
                assert abs((d*density[0,2]-a*density[2,2])**2-r2*density[2,2]**2) < 1e-12
    exceptional = []
    for theta in (-0.18, 0.23, 0.62):
        u, v = ordinary_gate(X, theta), 1j*Y
        weights = np.array([np.sqrt(2), 1, 1]) / (2 + np.sqrt(2))
        block = selector(weights, [I, u, v])
        target = normalize(I + normalize(u + v))
        errors.append(np.linalg.norm(normalize(block) - target))
        exceptional.append(float(np.trace(block.conj().T @ block).real / 2))
    assert max(errors) < 1e-12 and min(successes) > 0.5
    return {"round": 2706, "independent": True, "oblique_zero_checks": cases,
            "relative_composite_clock_cases": len(successes),
            "minimum_relative_clock_second_success": round(min(successes), 12),
            "max_gate_or_joint_partner_error_12dp": round(float(max(errors)), 12),
            "exception_constant_norm_outside_cap": np.round(exceptional, 12).tolist()}


if __name__ == "__main__":
    data = experiment()
    path = Path(__file__).with_name("independent_results.json")
    if "--check" in sys.argv:
        assert data == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("2706 independent PASS", hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:12])
