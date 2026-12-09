"""Four-dimensional pair-production color factors and a geometric threshold control."""
import argparse
from fractions import Fraction
import json
from math import sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def generators(n):
    matrices = []
    for i in range(n):
        for j in range(i):
            m = np.zeros((n, n), complex)
            m[i, j] = m[j, i] = 0.5
            matrices.append(m)
            m = np.zeros((n, n), complex)
            m[i, j], m[j, i] = 0.5j, -0.5j
            matrices.append(m)
    for j in range(1, n):
        diagonal = [1] * j + [-j] + [0] * (n - j - 1)
        matrices.append(np.diag(diagonal) / sqrt(2 * j * (j + 1)))
    gram = [[np.trace(a @ b) for b in matrices] for a in matrices]
    assert np.allclose(gram, np.eye(n*n-1) / 2)
    return matrices


def rational(value):
    f = Fraction(float(value)).limit_denominator(100000)
    assert abs(float(f) - value) < 1e-12
    return str(f)


def color_factors():
    color = [np.kron(g, np.eye(2)) for g in generators(3)]
    weak = [-np.kron(np.eye(3), g.T) for g in generators(2)]
    y = [sqrt(3/5) * (-1/3 - 1/2) * np.eye(6)]
    mixed = {}
    for name, group_a, group_b in [('Y+weak',y,weak), ('Y+color',y,color),
                                    ('weak+color',weak,color)]:
        traces = []
        for a in group_a:
            for b in group_b:
                assert np.allclose(a @ b, b @ a)
                c = a @ b
                traces.append(np.vdot(c, c).real / 6)
        mixed[name] = rational(np.mean(traces))
    single = {}
    for name, group in [('color',color), ('weak',weak), ('Y',y)]:
        amplitude = sum(g @ g for g in group) / sqrt(len(group))
        assert np.allclose(amplitude, np.eye(6) * np.trace(amplitude) / 6)
        single[name] = rational(np.vdot(amplitude, amplitude).real / 6)
    assert list(mixed.values()) == ['5/48','5/72','1/24']
    assert list(single.values()) == ['2/9','3/16','25/144']
    return {'mixed_initial_incoherent_rate_divided_by_6_and_common_factor':mixed,
            'same_group_coherent_singlet_YM_only':single}


def threshold(char, radius_two):
    # Shifting either momentum by 12 preserves its character; a minimizing
    # representative exists with each component between -6 and 6.
    candidates = [(Fraction(i*i) + Fraction(j*j) / radius_two**2, i, j)
                  for i in range(-6,7) for j in range(-6,7)
                  if (i + 6*j-char) % 12 == 0]
    best = min(row[0] for row in candidates)
    analytic = min(16, 4+1/radius_two**2) if char == 4 else min(36,1/radius_two**2)
    assert best == analytic
    return {'lowest_laplacian_eigenvalue':str(best),
            'pair_energy_times_R1':round(2*sqrt(float(best)),10),
            'minimizing_momenta':[list(row[1:]) for row in candidates if row[0]==best]}


def run():
    return {'gauge_amplitudes':color_factors(),
            'smooth_flat_control_first_pair':{
                str(r): {str(j):threshold(j,r) for j in (4,6)}
                for r in [Fraction(1,10),Fraction(1,4),Fraction(1)]}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    results = run()
    path = HERE / 'independent_results.json'
    if args.check:
        assert json.loads(path.read_text(encoding='utf-8')) == results
        print('3162 independent OK')
    else:
        path.write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
