"""Audit the calibrated spatial links, slice topology and a physical two-arm reader."""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1., -1.])
LINK = [-(Z + 1j * X) / 2, -(Z + 1j * Y) / 2, -Z / 2]


def hamiltonian(k, mass):
    h = mass * Z.astype(complex)
    for phase, coupling in zip(np.exp(1j * np.array(k)), LINK):
        h += phase * coupling + phase.conjugate() * coupling.conj().T
    expected = X * np.sin(k[0]) + Y * np.sin(k[1]) + Z * (mass - sum(np.cos(k)))
    assert np.allclose(h, expected)
    return h


def slice_index(kz, size, mass):
    phases = 2 * np.pi * np.arange(size) / size
    upper = np.array([[np.linalg.eigh(hamiltonian([kx, ky, kz], mass))[1][:, 1]
                       for ky in phases] for kx in phases])
    links = [(upper.conj() * np.roll(upper, -1, axis=d)).sum(axis=2) for d in (0, 1)]
    a, b = links
    assert min(np.min(abs(a)), np.min(abs(b))) > 0.5
    loop = a * np.roll(b, -1, axis=0) * np.roll(a, -1, axis=1).conj() * b.conj()
    result = np.angle(loop).sum() / (2 * np.pi)
    assert abs(result - round(result)) < 1e-10
    return round(result)


def optical_ports(k):
    bs = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
    return bs @ np.diag([1., -1j * np.exp(1j * k)]) @ bs


def verify():
    config = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    prior = json.loads((next(ROOT.parent.parent.glob("archive_*/" + str(config["parent_round"]))) / "results.json").read_text(encoding="utf-8"))
    fourth = Fraction(prior["local_unilateral_acceptance_from_independent_accepted_W"]["4"])
    weak = Fraction(prior["conditional_charge_probabilities"]["4"]["-3"])
    assert fourth * weak == Fraction(8, 2401)
    mass = config["onsite_mass"]
    slice_values = [slice_index(k, n, mass) for n in config["slice_grid"] for k in [0, np.pi]]
    assert slice_values == [-1, 0] * len(config["slice_grid"])
    for sign in (-1, 1):
        k = np.array([0., 0., sign * np.pi / 2])
        assert np.linalg.norm(hamiltonian(k, mass)) < 1e-12
        columns = []
        for direction in np.eye(3):
            step = 1e-5 * direction
            slope = (hamiltonian(k + step, mass) - hamiltonian(k - step, mass)) / 2e-5
            columns.append([np.trace(slope @ s).real / 2 for s in (X, Y, Z)])
        assert abs(np.linalg.det(columns) - sign) < 1e-8
    projector = np.diag([1., 0.])
    for k in np.linspace(-np.pi, np.pi, 25):
        reader = optical_ports(k)
        weight = abs(reader[0, 0]) ** 2
        assert np.isclose(weight, (1 + np.sin(k)) / 2)
        full = [np.kron(reader.conj().T @ projector @ reader, spin / 2) for spin in (X, Y, Z)]
        assert np.linalg.norm(full[0] @ full[1] - full[1] @ full[0] - 1j * full[2]) < 1e-12
        a, b, c = [op[:2, :2] for op in full]
        ratio = np.linalg.norm(a @ b - b @ a - 1j * c, 2) * 2
        assert np.isclose(ratio, weight * (1 - weight))
        routed = reader.conj().T @ np.diag([-1, 1]) @ reader
        assert np.isclose(abs(routed[1, 0]) ** 2, 4 * weight * (1 - weight))
    width = np.pi * float(Fraction(config["width_over_pi"]))
    return {"L_probability_from_four_accepted_W": str(fourth * weak),
            "cube_orientation_negative_positive": [-1, 1],
            "upper_slice_chern_at_zero_pi": slice_values,
            "sharp_mirror_leakage_within_width": round(np.sin(width / 2) ** 2, 12),
            "max_weak_bracket_defect_in_generator_units": "1/4",
            "midpoint_central_pulse_other_port_probability": 1}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = verify()
    path = ROOT / "results.json"
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print("PASS", hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
