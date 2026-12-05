"""Use full external-leg sums to test flavour-space soft charges."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rates_for_turn(first, second, hard, theta, settings, data):
    p = data["momentum"]
    energy_a = np.hypot(p, data["mass_a"])
    energy_b = np.hypot(p, data["mass_b"])
    x = np.kron(first, np.eye(second.shape[0]))
    y = np.kron(np.eye(first.shape[0]), second)
    dimension = len(x)

    def legs(angle, z):
        projected = p * np.exp(1j * angle) / np.sqrt(2)
        return ((z * energy_a - projected)**2 * x / energy_a
                + (z * energy_b + projected)**2 * y / energy_b)

    result = []
    amplitudes = []
    for z in settings:
        amplitude = legs(theta, z) @ hard - hard @ legs(0, z)
        amplitudes.append(amplitude)
        result.append(float(np.linalg.norm(amplitude, "fro")**2 / dimension))
    return np.array(result), amplitudes, x-y


def run():
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    rng = np.random.default_rng(data["seed"])
    z = data["step"] * np.arange(-2, 3)
    h = data["step"]
    p = data["momentum"]
    c = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    a = c @ np.diag(data["diagonal_a"]) @ c.conj().T
    b = c @ np.diag(data["diagonal_b"]) @ c.conj().T
    q, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j*rng.normal(size=(4, 4)))
    u = q @ np.diag([.82, .6, .45, .3])
    exact, matrices, diff = rates_for_turn(a, b, u, np.pi/2, z, data)
    A = (matrices[3] - matrices[1]) / (2*h)
    B = (matrices[3]+matrices[1]-2*matrices[2])/(2*h*h)
    assert np.allclose(A, np.sqrt(2)*p*(u@diff-1j*diff@u))
    assert np.isclose(np.linalg.norm(A)**2, 2*p*p*(
        np.linalg.norm(u@diff)**2+np.linalg.norm(diff@u)**2))
    eps = float(np.max(np.abs(exact-exact[2])))
    min_s = float(np.linalg.svd(u, compute_uv=False).min())
    inferred = (eps/h**2 + 2*np.sqrt(exact[2])*np.sqrt(5*eps/(12*h**4))) / (4*p*p*min_s**2)
    true_variance = np.linalg.norm(diff)**2 / len(diff)
    assert true_variance <= inferred and np.linalg.norm(B)**2/4 <= 5*eps/(12*h**4)
    uu = np.kron(c, c)
    matched = uu @ np.diag([1, 0, 0, 1]) @ uu.conj().T
    swap = np.eye(4)[[0, 2, 1, 3]]
    blind, _, _ = rates_for_turn(a, b, matched, np.pi/2, z, data)
    backward, _, _ = rates_for_turn(a, b, swap, np.pi, z, data)
    common, _, _ = rates_for_turn(.9*np.eye(2), .9*np.eye(2), u, np.pi/2, z, data)
    assert np.ptp(exact) > .01 and np.ptp(common)<1e-12
    assert np.ptp(blind)<1e-12 and np.max(backward)<1e-24
    return {"round":2759, "full_rank_right_angle":np.round(exact,8).tolist(),
            "common_scalar_max_difference":round(float(np.ptp(common)),10),
            "matched_sector_hard_probability":round(float(np.linalg.norm(matched)**2/4),8),
            "matched_sector_rates":np.round(blind,8).tolist(),
            "backward_swap_rates":np.round(backward,8).tolist(),
            "true_charge_variance":round(float(true_variance),8),
            "certified_upper_bound":round(float(inferred),8)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    encoded = (json.dumps(run(), indent=2)+"\n").encode()
    target = HERE/"results.json"
    if args.check:
        assert target.read_bytes() == encoded
    else:
        target.write_bytes(encoded)
    print("2759 main", hashlib.sha256(encoded).hexdigest()[:12])
