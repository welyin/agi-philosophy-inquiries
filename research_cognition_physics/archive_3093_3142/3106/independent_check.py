"""Independent two-control test; the matter metric stays fixed on every setting."""
from argparse import ArgumentParser
from itertools import combinations, permutations, product
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
LORENTZ = np.array([1, -1, -1, -1])


def constituents(alpha):
    frames, signs, tags = [], [], []
    for axis, share in enumerate(alpha):
        for label in (-1, 1):
            covector = np.eye(4)[axis] * np.sqrt((1 + label * share) / 2)
            frames.append(covector)
            signs.append(LORENTZ[axis])
            tags.append(label)
    return np.array(frames), np.array(signs), np.array(tags)


def photon_action(frames, signs, tags, eta, electric, magnetic):
    field = np.zeros((4, 4))
    field[0, 1:] = electric
    field[1:, 0] = -np.array(electric)
    for value, (i, j) in zip(magnetic, [(2, 3), (3, 1), (1, 2)]):
        field[i, j] = value
        field[j, i] = -value
    # Build dual two-form with the permutation definition, independent of a metric.
    dual = np.zeros_like(field)
    for p in permutations(range(4)):
        parity = (-1)**sum(p[i] > p[j] for i, j in combinations(range(4), 2))
        dual[p[0], p[1]] += parity * field[p[2], p[3]] / 2
    weights = signs[:, None] * signs[None, :] * (1 + eta * tags[:, None] * tags[None, :])
    u = frames @ dual @ frames.T
    return np.sum(np.triu(weights * u**2, k=1)) / 2


def maxwell_constants(alpha, eta):
    frames, signs, tags = constituents(alpha)
    g = frames.T @ np.diag(signs) @ frames
    assert np.allclose(g, np.diag(LORENTZ))
    basis, zero = np.eye(3), np.zeros(3)
    electric = [2 * photon_action(frames, signs, tags, eta, e, zero) for e in basis]
    magnetic = [-2 * photon_action(frames, signs, tags, eta, zero, b) for b in basis]
    return np.array(electric), np.array(magnetic)


def calculate():
    a, b, eta = 0.6, 0.4, 0.5
    for i in range(4):
        for signed in (-0.9, 0.0, 0.8):
            solo = np.zeros(4)
            solo[i] = signed
            e, h = maxwell_constants(solo, eta)
            assert np.allclose(e, 1) and np.allclose(h, 1)
    differences = {}
    for s, t in product((-1, 1), repeat=2):
        e, h = maxwell_constants([s*a, t*b, 0, 0], eta)
        # k || z: E_x corresponds to B_y, E_y corresponds to B_x.
        vx_sq, vy_sq = h[1] / e[0], h[0] / e[1]
        assert np.isclose(vx_sq, 1) and np.isclose(vy_sq, 1 + eta*s*t*a*b)
        differences[(s,t)] = vy_sq - vx_sq
    mixed = sum(s*t*value for (s,t), value in differences.items())
    assert np.isclose(mixed, 4*eta*a*b)
    frames, _, _ = constituents([a, b, 0, 0])
    unweighted_eigenvalues = np.linalg.eigvalsh(frames.T @ frames)
    assert np.allclose(unweighted_eigenvalues, 1)
    return {
        "condition": "Two controls change constituent shares while the effective material metric is identical.",
        "eta": eta, "signed_share_magnitudes": [a, b],
        "squared_phase_speeds_relative_matter_z_parallel": [1, 1+eta*a*b],
        "squared_phase_speeds_relative_matter_z_antiparallel": [1, 1-eta*a*b],
        "polarization_delta_time_over_matter_light_time_same_opposite_controls":
            [(1+x)**(-0.5)-1 for x in [eta*a*b, -eta*a*b]],
        "four_setting_signed_squared_speed_contrast": mixed,
        "eta_inverted_from_contrast": mixed/(4*a*b),
        "eta_width_from_four_splittings_individually_bounded_by_0p001": 0.001/(a*b),
        "positive_only_Gram_eigenvalues": unweighted_eigenvalues.tolist()
    }


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    outfile = HERE / "independent_results.json"
    data = calculate()
    if options.check:
        saved = json.loads(outfile.read_text(encoding="utf-8"))
        assert saved.keys() == data.keys()
        for key, value in data.items():
            if isinstance(value, str):
                assert value == saved[key]
            else:
                assert np.allclose(value, saved[key], rtol=1e-13, atol=1e-14)
        print("3106 independent: signature, inactive single redistributions, four setting contrast verified")
    else:
        outfile.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
