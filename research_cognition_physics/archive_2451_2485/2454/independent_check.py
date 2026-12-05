"""Passive four-channel magnetic reversal and finite-band calibration."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent


def unitary_completion(out_angle, in_angle, R, T):
    X = np.array([[np.sqrt(R), np.sqrt(T)], [np.sqrt(T), -np.sqrt(R)]])
    Y = np.sqrt(1-R-T)*np.eye(2)
    base = np.block([[X, Y], [Y, -X.T]])

    def extended_rotation(angle):
        c, s = np.cos(angle), np.sin(angle)
        Z = np.zeros((2, 2))
        return np.block([[np.eye(2), Z], [Z, np.array([[c, -s], [s, c]])]])

    S = extended_rotation(out_angle) @ base @ extended_rotation(in_angle)
    assert np.allclose(S.T @ S, np.eye(4), atol=1e-13, rtol=0)
    return S


def sharp_linear_bounds(p, A, budget, contrast):
    """Put fixed weighted partial absorptance into cheapest or dearest bins."""
    def evaluate(order):
        remaining = budget
        result = np.zeros(len(p))
        for j in order:
            paid = min(remaining, p[j]*A[j])
            result[j] = paid/p[j]
            remaining -= paid
        assert abs(remaining) < 2e-14
        return float(p @ (result*contrast))

    order = np.argsort(contrast)
    return evaluate(order), evaluate(order[::-1])


def nums(x):
    return np.round(x, 12).tolist()


def run():
    parent = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    n = np.array(parent["test_occupations"])
    assert np.allclose(n, [0.10, 0, 0.25, 0.35], atol=1e-15, rtol=0)
    R, T, A = .90, .02, .08
    S = unitary_completion(0., np.pi/2, R, T)
    F, B = S*S, S.T*S.T
    assert np.allclose(F[:2,:2], B[:2,:2])
    assert np.allclose(F[2:,0], [A,0]) and np.allclose(F[0,2:], [0,A])
    assert np.allclose(F[2:,0], B[0,2:])
    thermal = [q[0,2:] @ n[2:] for q in (F, B)]
    all_out = [q[0] @ n for q in (F, B)]
    assert np.allclose(np.array(all_out)-thermal, n[0]*R+n[1]*T)
    singular_range = sorted(A*n[2:])
    for angle in np.linspace(0, np.pi/2, 51):
        other = unitary_completion(0, angle, R, T)**2
        out = other[0,2:] @ n[2:]
        assert singular_range[0]-1e-14 <= out <= singular_range[1]+1e-14

    omega = np.array([1., 4.])
    beta = np.log1p(1/n[2:])
    energies = omega[:,None] / np.expm1(omega[:,None]*beta)
    p = np.array([.5, .5])
    a = A*np.ones(2)
    baseline = p @ (a*energies[:,1])
    contrast = energies[:,0]-energies[:,1]
    bounds = baseline+np.array(sharp_linear_bounds(p, a, A/2, contrast))
    endpoints = []
    # Every assignment is checked with an independent four-port unitary in each bin.
    for pair in ((0.,np.pi/2),(np.pi/2,0.)):
        S_bins = [unitary_completion(angle, 0., R, T) for angle in pair]
        partial = np.array([z[2,0]**2 for z in S_bins])
        rows = np.array([z.T[0,2:]**2 for z in S_bins])
        assert abs(p@partial-A/2) < 2e-14
        power = p @ np.sum(rows*energies, axis=1)
        endpoints.append(power)
    assert np.allclose(sorted(endpoints), bounds, atol=1e-13, rtol=0)
    return dict(channel_order=["e","t","u","v"], model="passive real unitary; transpose on reversed bias",
                R=R,T=T,A=A,occupations=n.tolist(),external_probabilities=nums(F[:2,:2]),
                named_absorption_forward=nums(F[2:,0]),named_emission_forward=nums(F[0,2:]),
                named_emission_reversed=nums(B[0,2:]),material_emission_plus_minus=nums(thermal),
                total_output_plus_minus=nums(all_out),same_bias_material_sharp_range=nums(singular_range),
                two_bin=dict(omega=omega.tolist(), thermal_beta_at_omega1=nums(beta),
                             equal_mode_weights=p.tolist(), equal_weight_probe_partial=A/2,
                             thermal_energy_per_mode=nums(energies), reverse_emission_sharp_range=nums(bounds),
                             width=nums(bounds[1]-bounds[0])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    arg = parser.parse_args()
    result = run()
    file = HERE/"independent_results.json"
    raw = (json.dumps(result, indent=2)+"\n").encode()
    if arg.check:
        assert result == json.loads(file.read_text(encoding="utf-8"))
    else:
        file.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
