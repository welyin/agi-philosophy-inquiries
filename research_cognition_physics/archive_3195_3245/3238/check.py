"""Rotate the real six-site ring, include every pair, compare virtual paths and the full spectrum."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
AXES = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3)
OCC = (np.arange(64)[:, None] >> np.arange(6)) & 1
ROOT = sum(v << j for j, v in enumerate(CFG["seed_bits"]))
OTHER = ROOT ^ 63
PERMS = np.array(list(itertools.permutations(range(6))), dtype=int)
PATHS = ROOT ^ np.bitwise_xor.accumulate(1 << PERMS, axis=1)[:, :-1]
FLIP = np.zeros((64, 64))
for w in range(64):
    for j in range(6):
        FLIP[w ^ (1 << j), w] = 1
INVERT = ((np.arange(64) << 3) & 63) | (np.arange(64) >> 3)
TETRAGONAL = np.diag([-0.5, -0.5, 1.0])
XY = np.array([[0., .5, 0], [.5, 0, 0], [0, 0, 0]])


def geometry(normal):
    a, b, c = np.delete(AXES, normal, axis=0)
    steps = np.array([a, -b, c, -a, b, -c])
    vertices = np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])
    pos = (vertices[:-1] + vertices[1:]) / 2
    pos -= pos.mean(axis=0)
    pos /= np.linalg.norm(pos[1] - pos[0])
    assert np.allclose(pos[:3], -pos[3:]) and np.max(abs(pos @ AXES[normal])) < 1e-13
    return pos


def solve(normal, strain, flip=None, pair_shift=0., cscale=1.):
    if flip is None:
        flip = CFG["relative_onsite_flip"]
    pos = geometry(normal) @ (np.eye(3) + strain).T
    left, right = np.triu_indices(6, 1)
    dist = np.linalg.norm(pos[left] - pos[right], axis=1)
    pair = cscale * dist ** (-6)
    step = np.minimum(right - left, 6 - right + left)
    pair = pair + pair_shift * ((step == 1).astype(float) - 2 * (step == 3).astype(float))
    pair_counts = OCC[:, left] * OCC[:, right]
    energy = pair_counts @ pair - CFG["relative_detuning"] * OCC.sum(axis=1)
    assert np.allclose(energy, energy[INVERT], atol=1e-12)
    costs = energy - energy[ROOT]
    flipped = OCC ^ OCC[ROOT]
    signs = 1 - 2 * OCC[ROOT]
    isolated = costs[ROOT ^ (1 << np.arange(6))]
    rebuilt = flipped @ isolated + (flipped[:, left] * flipped[:, right]) @ (signs[left] * signs[right] * pair)
    assert np.allclose(rebuilt, costs)
    assert abs(costs[OTHER]) < 1e-11 and np.min(np.delete(costs, [ROOT, OTHER])) > 0
    sixth = flip ** 6 * np.sum(1 / np.prod(costs[PATHS], axis=1))
    h = np.diag(costs) + flip * FLIP
    e, u = np.linalg.eigh(h)
    parity = np.sum(u.T[:2] * u[INVERT, :2].T, axis=1)
    assert np.allclose(parity, [1., -1.], atol=1e-7) and np.allclose(h, h[np.ix_(INVERT, INVERT)])
    gap = e[1] - e[0]
    amplitude = u @ (np.exp(-1j * (e - e[0]) * np.pi / gap) * u[ROOT])
    directions = (pos[left] - pos[right]) / dist[:, None]
    pair_difference = (u[:, 1] ** 2 - u[:, 0] ** 2) @ pair_counts
    distance_energy = cscale * dist ** (-6)
    contributions = -6 * distance_energy * pair_difference
    hf_shear = np.einsum("i,ij,jk,ik->", contributions, directions, XY, directions)
    return dict(paths_2K=2 * sixth, gap=gap, higher_gap=e[2] - e[1],
                actual_bare_alternating_to_other_at_half_beat=abs(amplitude[OTHER]) ** 2,
                pair_force_shear_log_derivative=hf_shear / gap,
                pair_force_hydro_log_derivative=sum(contributions) / gap,
                alternating_weights=((u[ROOT, :2] ** 2) + (u[OTHER, :2] ** 2)).tolist(),
                one_flip_costs=costs[ROOT ^ (1 << np.arange(6))].tolist(),
                bare_min_intermediate=np.min(np.delete(costs, [ROOT, OTHER])))


def evaluate():
    zero = np.zeros((3, 3))
    base = solve(0, zero)
    step = CFG["hydro_step"]
    def hydro(s):
        plus, minus = solve(0, s * np.eye(3)), solve(0, -s * np.eye(3))
        return {key: np.log(plus[key] / minus[key]) / (2 * s) for key in ("gap", "paths_2K")}
    deriv = hydro(step)
    assert abs(hydro(step / 2)["gap"] - deriv["gap"]) < 2e-5
    assert abs(base["pair_force_hydro_log_derivative"] - deriv["gap"]) < 2e-5
    normal_rows = []
    shear = CFG["engineering_xy_shear"]
    for k, n in enumerate(AXES):
        expected = -n[0] * n[1] * deriv["gap"] / 2
        assert abs(solve(k, zero)["pair_force_shear_log_derivative"] - expected) < 1e-5
        sp = solve(k, step * XY)
        sm = solve(k, -step * XY)
        actual = np.log(sp["gap"] / sm["gap"]) / (2 * step)
        assert abs(expected - actual) < 1e-5
        tensor_plus = solve(k, CFG["probe_tetragonal_strain"] * TETRAGONAL)
        check_plus, check_minus = solve(k, step * TETRAGONAL), solve(k, -step * TETRAGONAL)
        neutral = np.log(check_plus["gap"] / check_minus["gap"]) / (2 * step)
        assert abs(neutral) < 5e-7
        changed = solve(k, shear * XY)
        normal_rows.append(dict(normal=n, predicted_log_slope=expected, direct_log_slope=actual,
                                energy_difference_force_over_V1=-base["gap"] * expected,
                                ratio_at_finite_shear=changed["gap"] / base["gap"],
                                linear_ratio_at_finite_shear=1 + expected * shear,
                                ratio_at_finite_tetragonal=tensor_plus["gap"] / base["gap"]))
    bad = solve(0, zero, pair_shift=CFG["pair_mimic_shift"])
    assert np.allclose(bad["one_flip_costs"], base["one_flip_costs"])
    hz = CFG["C6_J_m6"] / CFG["spacing_m"] ** 6 / CFG["h_J_s"]
    w = CFG["C6_total_width_J_m6"] / CFG["C6_J_m6"]
    c_box = [solve(0, zero, cscale=1 + sg * w)["gap"] * hz for sg in [-1, 1]]
    strong = solve(0, zero, flip=CFG["second_flip"])
    return dict(V1_over_h_Hz=hz, bare=base, hydrostatic_log_length_slope=deriv,
                normal_rows=normal_rows, strong_drive=strong, central_frequency_Hz=base["gap"] * hz,
                half_exchange_s=1 / (2 * base["gap"] * hz),
                frequency_Hz_at_C6_bracket_endpoints_with_fixed_drive_and_detuning=c_box,
                competing_radial_pair_model=bad, competitor_to_base_gap=bad["gap"] / base["gap"])


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (tuple, list, np.ndarray)):
        return [clean(x) for x in v]
    return float(f"{float(v):.10g}")


def agree(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(agree(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(agree(x, y) for x, y in zip(a, b))
    return np.isclose(a, b, rtol=3e-6, atol=3e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    arg = parser.parse_args()
    data = clean(evaluate())
    path = HERE / "results.json"
    if arg.check:
        assert agree(data, json.loads(path.read_text(encoding="utf-8")))
        print("3238 all 720 paths, affine mechanics and complete ring passed")
    else:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
