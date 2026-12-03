"""Pressure-test the finite parent-return witness against the frozen eight-site graph."""
import argparse
import hashlib
import json
import math
import runpy
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SCALE = 10**32
GRID = 10**12


def certified_lags(h2, step, count):
    """Bound each lag without trusting a numerical eigenvalue or trigonometric library."""
    dim = len(h2)
    norm = max(sum(abs(x) for x in row) for row in h2) * Fraction(1, 2)
    squarings = 0
    while norm * step > Fraction(2**squarings, 4):
        squarings += 1
    denom = 2 * 2**squarings
    term = np.eye(dim, dtype=int).astype(object) * SCALE
    re = term.copy()
    im = np.zeros_like(term)
    for k in range(1, 25):
        term = (term @ h2 * step) // (denom * k)
        if k % 4 == 0:
            re += term
        elif k % 4 == 1:
            im -= term
        elif k % 4 == 2:
            re -= term
        else:
            im += term

    product_error = Fraction(2 * dim, SCALE)
    err = 24 * product_error + Fraction(4, 3 * 4**25 * math.factorial(25))
    for _ in range(squarings):
        re, im = (re @ re - im @ im) // SCALE, (re @ im + im @ re) // SCALE
        assert err < 1
        err = 3 * err + product_error

    current_re = np.eye(dim, dtype=int).astype(object) * SCALE
    current_im = np.zeros_like(current_re)
    lag_error = Fraction(0)
    lags = [(GRID, 0)]
    quantum = SCALE // GRID
    for _ in range(1, count):
        current_re, current_im = (
            (current_re @ re - current_im @ im) // SCALE,
            (current_re @ im + current_im @ re) // SCALE,
        )
        lag_error = 2 * lag_error + err + product_error
        lags.append(tuple((int(m[0, 0]) + quantum // 2) // quantum
                          for m in (current_re, current_im)))
    return lags, lag_error


def verify_positive(lags, lower):
    """Sylvester's criterion on an integer realification, with exact Bareiss divisions."""
    n = len(lags)
    re = [[lags[abs(j-i)][0] for j in range(n)] for i in range(n)]
    im = [[(1 if j >= i else -1) * lags[abs(j-i)][1] for j in range(n)]
          for i in range(n)]
    full = [r + [-b for b in s] for r, s in zip(re, im)]
    full.extend(s + r for r, s in zip(re, im))
    diag_shift = lower * GRID
    assert diag_shift.denominator == 1
    for i in range(2 * n):
        full[i][i] -= int(diag_shift)
    previous = 1
    for k in range(2 * n):
        pivot = full[k][k]
        assert pivot > 0
        for i in range(k + 1, 2 * n):
            for j in range(k + 1, 2 * n):
                numerator = pivot * full[i][j] - full[i][k] * full[k][j]
                full[i][j], rem = divmod(numerator, previous)
                assert rem == 0
        previous = pivot


def schedule(matrix, item):
    n, step = item['times'], item['step']
    integers = np.rint(2 * matrix.real).astype(int).astype(object)
    assert np.max(abs(matrix - 0.5 * integers)) == 0
    lags, arithmetic_error = certified_lags(integers, step, n)
    verify_positive(lags, Fraction(item['integer_matrix_test']))
    gram_perturbation = (n - 1) * (2 * arithmetic_error + Fraction(1, GRID))
    assert gram_perturbation < Fraction(item['integer_matrix_test']) - Fraction(item['safe_bound'])
    amplitudes = [complex(a, b) / GRID for a, b in lags]
    gram = np.array([[amplitudes[j-i] if j >= i else amplitudes[i-j].conjugate()
                      for j in range(n)] for i in range(n)])
    eigenvalues, vectors = np.linalg.eigh(matrix)
    direct = np.exp(-1j * np.outer(np.arange(n) * step, eigenvalues)) @ abs(vectors[0])**2
    assert np.max(abs(direct - amplitudes)) < 6e-11
    sample_error = float(item['sampling'])
    total = sample_error + float(item['systematic'])
    assert 2 * (n-1) * total < float(item['safe_bound'])
    runs = math.ceil(4 * math.log(4 * (n-1) / 0.01) / sample_error**2)
    return dict(points=n, step=step, maximum_lag=(n-1)*step,
                real_im_lags_units_1e_minus12=lags,
                arithmetic_gram_error_less_than_1e_minus10=gram_perturbation < Fraction(1, 10**10),
                certified_minimum_above=float(item['safe_bound']),
                minimum_eigenvalue_approx=round(float(np.linalg.eigvalsh(gram)[0]), 11),
                all_runs_per_quadrature_sufficient_at_joint_99_percent=runs,
                all_runs_across_nonzero_lags_sufficient=runs * 2 * (n-1),
                maximum_time_in_seconds_if_J0_over_h_1kHz=round((n-1)*step / (2*math.pi*1000), 9))


def run():
    spec = json.loads((HERE/'inputs.json').read_bytes())
    old = HERE.parent/'2147'
    cfg = json.loads((old/'inputs.json').read_bytes())
    apparatus = runpy.run_path(str(old/'check.py'))
    M = cfg['periodic_cells']
    assert M == 8 and cfg['onsite_parent_contact_and_link_pair'] == [0, 3, 4]
    assert cfg['onsite_birth_g'] == 1.5
    matrix = apparatus['build'](cfg, *cfg['assisted_single_material_hops'], 0)
    parent = np.eye(3*M)[:, ::3]
    ranks = []
    for a, b in (cfg['assisted_single_material_hops'], cfg['competing_hops_same_zero_momentum_spectrum']):
        h = apparatus['build'](cfg, a, b, 0)
        block = np.concatenate([parent, h @ parent, h @ h @ parent], axis=1)
        ranks.append(int(np.linalg.matrix_rank(block, tol=1e-11)))
    assert ranks == [23, 24]
    groups = []
    visible = []
    for j in range(M//2 + 1):
        e, v = np.linalg.eigh(apparatus['symbol'](cfg, 1, 1, j*2*math.pi/M))
        w = abs(v[0])**2 * (1 if j in (0, M//2) else 2)/M
        mask = w > 1e-12
        visible.extend(float(x) for x in e[mask])
        groups.append(dict(momentum_index=j, energy=[round(float(x), 9) for x in e[mask]],
                           local_weight=[round(float(x), 10) for x in w[mask]]))
    assert len(visible) == 14 and min(np.diff(sorted(visible))) > 1e-5
    return dict(groups=groups, local_energies=len(visible), all_parent_cyclic_ranks=ranks,
                schedules=[schedule(matrix, item) for item in spec['schedules']])


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--check', action='store_true')
    result_path = HERE/'results.json'
    raw = (json.dumps(run(), ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    if cli.parse_args().check:
        assert result_path.read_bytes() == raw, 'frozen result differs'
    else:
        result_path.write_bytes(raw)
    print('2149 ' + hashlib.sha256(raw).hexdigest()[:12])
