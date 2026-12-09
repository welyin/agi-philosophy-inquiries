"""Reversible bank flag and fixed-point return on the actual tensor/vector sector."""
from itertools import product
import json
import math
from pathlib import Path
import sys

import numpy as np


BOX = 128
RATE = 1.
BETA_REF = math.sin(2*math.pi*4/BOX)
SINGULAR = np.array([1/math.sqrt(2), math.sqrt(2/3)])
TIMES = np.pi/(2*RATE*BETA_REF*SINGULAR)


def rotation(i, angle):
    axis = np.eye(3)[i]
    cross = np.cross(axis, np.eye(3)).T
    return np.eye(3)+np.sin(angle)*cross+(1-np.cos(angle))*(cross@cross)


def field(indices):
    k = 2*np.pi*np.array(indices)/BOX
    r = rotation(2, k[2]) @ rotation(1, k[1]) @ rotation(0, k[0])
    anti = (r-r.T)/2
    return np.array([anti[2, 1], anti[0, 2], anti[1, 0]])


def tensor_basis():
    unit = np.eye(3)
    tensors = [np.diag([1., -1, 0])/math.sqrt(2),
               np.diag([1., 1, -2])/math.sqrt(6)]
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        pair = np.outer(unit[i], unit[j])
        tensors.append((pair+pair.T)/math.sqrt(2))
    return tensors


def scalar_survival(ratio, errors):
    angles = TIMES * (1+np.array(errors)) * RATE * BETA_REF * ratio
    return np.prod(np.cos(np.outer(SINGULAR, angles)), axis=1)


def unitary_action(h, time):
    eigen, vectors = np.linalg.eigh(h)
    return (vectors * np.exp(-1j*eigen*time)) @ vectors.T.conj()


def direct(indices, errors):
    b = field(indices)
    ratio = np.linalg.norm(b)/BETA_REF
    divergence = np.column_stack([tensor @ b for tensor in tensor_basis()])
    _, singular, right = np.linalg.svd(divergence, full_matrices=True)
    np.testing.assert_allclose(singular, np.linalg.norm(b)*SINGULAR[[1, 0, 0]], atol=5e-14)
    dark = right[3:].T @ right[3:]
    tensor = np.eye(11)[:, :5]
    ps = tensor @ tensor.T
    pv = np.eye(11)-ps
    w = np.eye(11, dtype=complex)
    for j, (time, error) in enumerate(zip(TIMES, errors)):
        h = np.zeros((11, 11))
        section = slice(5+3*j, 8+3*j)
        h[section, :5] = RATE*divergence
        h[:5, section] = RATE*divergence.T
        w = unitary_action(h, time*(1+error)) @ w
    phase = np.exp(1j*np.pi/3)
    rs = np.eye(11)+(phase-1)*ps
    rv = np.eye(11)+(phase-1)*pv
    amplified = w @ rs @ w.conj().T @ rv @ w
    s = tensor.T @ w @ tensor
    cube = tensor.T @ amplified @ tensor
    np.testing.assert_allclose(cube, phase*s@s.conj().T@s, atol=3e-13)
    isometry = np.vstack([amplified.conj().T @ flag @ amplified @ tensor
                          for flag in (ps, pv)])
    ideal = np.vstack([tensor@dark, tensor@(np.eye(5)-dark)])
    dnorm = float(np.linalg.norm(isometry-ideal, 2))
    max_survival = max(abs(scalar_survival(ratio, errors)))
    assert abs(dnorm-math.sqrt(2)*max_survival**3) < 1e-12
    # A maximally entangled material and five-level spectator: Choi pure-state overlap.
    entangled_overlap = np.trace(ideal.conj().T@isometry)/5
    entangled_infidelity = max(0., 1-abs(entangled_overlap)**2)
    return dict(indices=list(indices), relative_divergence=float(ratio),
                m1_m0_raw_survival=list(scalar_survival(ratio, errors)),
                isometry_error=dnorm, entangled_infidelity=entangled_infidelity)


def compute():
    # Monotone absolute-cosine bound on each of two factors in the working interval.
    endpoints = np.array([.85*.98, 1.15*1.02])
    def max_cos(multiplier):
        phase = (np.pi/2)*multiplier*endpoints
        assert phase[0]>0 and phase[1]<np.pi
        return float(max(abs(np.cos(phase))))
    eps = max_cos(1)*max(max_cos(SINGULAR[0]/SINGULAR[1]),
                          max_cos(SINGULAR[1]/SINGULAR[0]))
    errors = [.02, -.02]
    selections = [(0, 0, 4), (2, 2, 2), (2, 2, -2), (1, 2, 3)]
    rows = [direct(index, errors) for index in selections]
    count = 0
    worst = 0.
    for index in product(range(-7, 8), repeat=3):
        if 2*np.pi*np.linalg.norm(index)/BOX > .35:
            continue
        ratio = np.linalg.norm(field(index))/BETA_REF
        if .85 <= ratio <= 1.15:
            count += 1
            worst = max(worst, max(abs(scalar_survival(ratio, errors))))
    assert worst <= eps
    return dict(box=BOX, calibration_indices=[0, 0, 4], rate=RATE,
                relative_band=[.85, 1.15], each_clock_error_max=.02,
                calibration_times=list(TIMES), nominal_total_seconds_in_inverse_rate_units=6*sum(TIMES),
                continuous_band=dict(original_norm_bound=eps, wrong_longitudinal_tag_bound=eps**6,
                                     coherent_label_isometry_norm_bound=math.sqrt(2)*eps**3),
                repeated_clock_errors=errors, low_shell_wavevector_count=count,
                finite_shell_raw_false_transverse_worst=worst**2,
                finite_shell_recycled_false_transverse_worst=worst**6,
                directional_holdouts=rows)


def check(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            check(a[key], b[key])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            check(x, y)
    else:
        assert math.isclose(a, b, rel_tol=5e-9, abs_tol=2e-13), (a, b)


if __name__ == '__main__':
    target = Path(__file__).with_name('independent_results.json')
    result = compute()
    if sys.argv[1:] == ['--check']:
        check(result, json.loads(target.read_text(encoding='utf-8')))
        print('3555 independent OK')
    elif not sys.argv[1:]:
        target.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    else:
        raise SystemExit('use --check or no argument')
