"""Track physical relative position and intrinsic spin in the two-cursor control."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
EYE = np.eye(3)
AXES = np.eye(3)


def generator(axis):
    return 1j * np.cross(axis, EYE).T


def projectors(axis):
    s = generator(axis)
    square = s @ s
    return [(square - s) / 2, EYE - square, (square + s) / 2]


def rotation(axis, angle):
    s = generator(axis)
    return EYE - 1j * np.sin(angle)[..., None, None] * s + (
        np.cos(angle)[..., None, None] - 1) * (s @ s)


def one_cursor(k):
    return rotation(AXES[2], k[..., 2]) @ rotation(AXES[1], k[..., 1]) @ rotation(AXES[0], k[..., 0])


def norm(a):
    return float(np.sum(abs(a) ** 2))


def probabilities(fields, returned, source):
    trace = np.trace(fields, axis1=-2, axis2=-1)[..., None, None]
    j2 = (fields + fields.swapaxes(-1, -2)) / 2 - trace * EYE / 3
    return {"same_site": norm(returned), "same_site_and_same_spin": abs(np.vdot(source, returned)) ** 2,
            "spin_zero_all_positions": norm(trace) / 3, "spin_two_all_positions": norm(j2)}


def relative_walk(source, k, steps, contact):
    # r=x1-x2, translation eigenvalue exp(i K.x2). Max |r_i| is 2t.
    side = 4 * steps + 1
    center = (2 * steps,) * 3
    fields = np.zeros((side, side, side, 3, 3), complex)
    fields[center] = source
    result = {}
    for t in range(1, steps + 1):
        for axis_index, axis in enumerate(AXES):
            ps = projectors(axis)
            out = np.zeros_like(fields)
            for m1, p1 in zip([-1, 0, 1], ps):
                left = p1 @ fields
                for m2, p2 in zip([-1, 0, 1], ps):
                    branch = left @ p2.T * np.exp(-1j * m2 * k[axis_index])
                    out += np.roll(branch, m1 - m2, axis=axis_index)
            fields = out
        fields[center] *= np.exp(-1j * contact)
        assert abs(norm(fields) - 1) < 2e-12
        if t in (1, 3, 5):
            result[str(t)] = probabilities(fields, fields[center], source)
    return result


def spectral_check(source, k, steps, side):
    momentum = np.arange(side) * (2 * math.pi / side)
    grid = np.stack(np.meshgrid(momentum, momentum, momentum, indexing="ij"), axis=-1)
    a = np.linalg.matrix_power(one_cursor(grid), steps)
    b = np.linalg.matrix_power(one_cursor(k - grid), steps)
    individual = a @ source @ b.swapaxes(-1, -2)
    return probabilities(individual / side ** 1.5, individual.mean(axis=(0, 1, 2)), source)


def near(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(near(a[x], b[x]) for x in a)
    return math.isclose(float(a), float(b), abs_tol=1e-11, rel_tol=1e-10)


def compute():
    roots = {"spin0": EYE / math.sqrt(3),
             "spin20": np.diag([-1., -1., 2.]) / math.sqrt(6),
             "spin22": np.outer([1, 1j, 0], [1, 1j, 0]) / 2}
    archive = {}
    for label, index, tag in [("singlet_slanted", [1, 2, 3], "spin0"),
                              ("tensor_axial_m2", [0, 0, 2], "spin22"),
                              ("tensor_slanted_m0z", [1, 2, 3], "spin20")]:
        k = 2 * math.pi * np.array(index) / 40
        source = roots[tag]
        u = one_cursor(k)
        free = relative_walk(source, k, 5, 0)
        for t in [1, 3, 5]:
            assert near(free[str(t)], spectral_check(source, k, t, 40))
        bound_kick = relative_walk(source, k, 5, math.pi)
        assert near(bound_kick["1"], free["1"])
        common = {}
        for t in [1, 3, 5]:
            power = np.linalg.matrix_power(u, t)
            matrix = power @ source @ power.T
            common[str(t)] = probabilities(matrix, matrix, source)
        archive[label] = {"common": common, "separate": free, "separate_pi_contact": bound_kick}
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute()
    path = HERE / "independent_results.json"
    if args.check:
        assert near(result, json.loads(path.read_text(encoding="utf-8")))
        print("3554 independent OK")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
