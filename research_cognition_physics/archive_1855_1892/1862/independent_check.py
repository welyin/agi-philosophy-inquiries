"""Two resolved E1 emissions, the relative-direction effect, and a separable bound."""
import argparse
import json
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
IDENTITY = np.eye(3)
PAIR_ID = np.eye(9)
OMEGA = IDENTITY.reshape(9) / np.sqrt(3)
SCALAR = np.outer(OMEGA, OMEGA)
SWAP = np.array([v.reshape(3, 3).T.ravel() for v in PAIR_ID])
ALIGNMENT = (SWAP + 3 * SCALAR) / 2


def angle_effect(h):
    return (1 - h) * PAIR_ID + (h - h**3) * (3 * ALIGNMENT - PAIR_ID) / 20


def sphere_integral(h):
    """Direct integral of two transverse projectors, without using spin sectors."""
    zeniths, weights = leggauss(5)
    nodes, relative_weights = leggauss(3)
    phi = 2 * np.pi * np.arange(10) / 10
    relative_phi = 2 * np.pi * np.arange(8) / 8
    result = np.zeros((9, 9))
    for z, wz in zip(zeniths, weights):
        sint = np.sqrt(1 - z*z)
        for az in phi:
            n = np.array([sint * np.cos(az), sint * np.sin(az), z])
            e = np.array([-np.sin(az), np.cos(az), 0])
            e_cross = np.cross(n, e)
            equator = np.outer(np.cos(relative_phi), e) + np.outer(np.sin(relative_phi), e_cross)
            second = np.zeros((3, 3))
            for lo, hi in [(-1, -h), (h, 1)]:
                for point, weight in zip(nodes, relative_weights):
                    x = (lo + hi + (hi - lo) * point) / 2
                    rays = x * n + np.sqrt(1 - x*x) * equator
                    second += weight * (hi - lo) / 2 * (2*np.pi) * (IDENTITY - rays.T @ rays / len(rays))
            result += wz * (2*np.pi / len(phi)) * np.kron(IDENTITY - np.outer(n, n), second)
    return result * (3 / (8*np.pi))**2


def calculate():
    h = Q(1, 2)
    factor = (h - h**3) / 20
    eigenvalues = [1 - h + factor * (3*t - 1) for t in (2, Q(-1, 2), Q(1, 2))]
    separable_max = 1 - h + 2 * factor
    assert eigenvalues == [Q(19, 32), Q(29, 64), Q(163, 320)]
    assert separable_max == Q(43, 80)
    effect = angle_effect(float(h))
    expected = np.sort([float(eigenvalues[0])] + [float(eigenvalues[1])]*3 + [float(eigenvalues[2])]*5)
    assert np.allclose(np.linalg.eigvalsh(effect), expected, atol=1e-13, rtol=0)
    for threshold in (0, 0.29, float(h), 0.83):
        assert np.max(np.abs(sphere_integral(threshold) - angle_effect(threshold))) < 1e-13
    product = PAIR_ID / 9
    axis_indices = [0, 4, 8]
    axes = np.diag(np.diag(SCALAR))
    for state in (product, axes, SCALAR):
        tensor = state.reshape(3, 3, 3, 3)
        assert np.allclose(np.trace(tensor, axis1=0, axis2=2), IDENTITY/3)
        assert np.allclose(np.trace(tensor, axis1=1, axis2=3), IDENTITY/3)
    for overlap in [0.0, 0.2, 0.8, 1.0]:
        joint = np.zeros((9, 4))
        for i, axis in enumerate(axis_indices):
            joint[axis, 0] = np.sqrt(overlap/3)
            joint[axis, i+1] = np.sqrt((1-overlap)/3)
        reduced = joint @ joint.T
        assert np.allclose(reduced, axes * (1-overlap) + SCALAR * overlap)
        assert abs(np.trace(reduced @ effect) - float(separable_max + Q(9, 160)*overlap)) < 1e-14
    # Directly test complex elliptic product dipoles, including opposite helicities.
    vectors = np.array([[1, 1j, 0], [0, 1, 1j], [0.5j, 1, -0.4], [1, 0, 0]])
    for v in vectors:
        for w in vectors.conj():
            first = np.outer(v, v.conj()) / np.vdot(v, v)
            second = np.outer(w, w.conj()) / np.vdot(w, w)
            theory = 1-float(h) + float(factor)*(3*np.trace(first.real @ second.real) - 1)
            assert abs(np.trace(effect @ np.kron(first, second)) - theory) < 1e-14
    source = json.loads((HERE.parent/'1859'/'results.json').read_text(encoding='utf-8'))['source']
    p_ready = Q(str(source['P_paid_X_per_four_four']))
    p_parent = Q(str(source['P_paid_X_per_original_parent_trial']))
    max_density = max(Q(1, 2) + (3*t-1)*p / 20 for t in (2, Q(-1, 2), Q(1, 2)) for p in (1, Q(-1, 2)))
    systematic = 4 * Q(3, 1000) * max_density + Q(3, 1000)
    assert max_density == Q(3, 4)
    return {
        'cost_two_payments_independent_four_four': str(p_ready**2),
        'cost_two_payments_independent_original_trials': str(p_parent**2),
        'P_abs_cos_gt_half': {'independent': '1/2', 'max_separable': str(separable_max), 'scalar_pair': str(eigenvalues[0])},
        'eigenvalues_scalar_antisymmetric_symmetric_traceless': list(map(str, eigenvalues)),
        'scalar_to_next_gap': str(eigenvalues[0]-max(eigenvalues[1:])),
        'classical_to_scalar_gap': str(eigenvalues[0]-separable_max),
        'max_relative_cos_density': str(max_density),
        'systematic_allowance_per_hypothesis': str(systematic),
        'separation_after_two_allowances': str(eigenvalues[0]-separable_max-2*systematic),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    options = parser.parse_args()
    values = calculate()
    target = HERE/'independent_results.json'
    if options.check:
        assert json.loads(target.read_text(encoding='utf-8')) == values
        print('1862 independent PASS')
    else:
        target.write_text(json.dumps(values, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
