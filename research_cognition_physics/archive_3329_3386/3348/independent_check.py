"""Independent angular-response bound for the charged weights of one E8 adjoint."""
import argparse
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


def doubled_charges():
    roots = []
    for i, j in itertools.combinations(range(8), 2):
        for a, b in itertools.product((-2, 2), repeat=2):
            v = [0] * 8
            v[i], v[j] = a, b
            roots.append(v)
    roots.extend(s for s in itertools.product((-1, 1), repeat=8) if math.prod(s) == 1)
    assert len(set(map(tuple, roots))) == 240
    return np.array(roots, dtype=np.int64)


def sphere_moments(q):
    counts = {}
    for degree in (2, 4, 6):
        count = 0
        for indices in itertools.combinations_with_replacement(range(8), degree):
            actual = Fraction(int(q[:, indices].prod(axis=1).sum()), 2**degree)
            ns = [indices.count(i) for i in range(8)]
            numerator = math.prod(math.prod(range(1, n, 2)) for n in ns)
            denom = math.prod(range(8, 8+degree, 2))
            expected = (Fraction(0) if any(n % 2 for n in ns)
                        else Fraction(240 * 2**(degree//2) * numerator, denom))
            assert actual == expected, (indices, actual, expected)
            count += 1
        counts[str(degree)] = count
    return counts


def evaluate():
    q = doubled_charges()
    counts = sphere_moments(q)
    w = q / 2
    frame = np.zeros((8, 3))
    frame[:4] = np.array([[1,-1,0,0], [1,1,-2,0], [1,1,1,-3]]).T / np.sqrt([2,6,12])
    source = np.array([2,-1,-1,0,0,0,0,0]) / np.sqrt(6)
    p = np.array([0,1,-1,0,0,0,0,0]) / np.sqrt(2)
    qprobe = np.array([1,1,1,-3,0,0,0,0]) / np.sqrt(12)
    a = w @ source
    m6 = [np.dot((w @ v)**2, a**6)/60 for v in (p,qprobe)]
    assert np.allclose(m6, [7/60,11/180], rtol=0, atol=1e-14)
    def response(direction, r):
        v = w @ frame
        return (v.T * np.cos(r * (w @ direction)/4)) @ v / 60
    def interval(r):
        s4 = 1-r**2/160+r**4/61440
        eps = (r/4)**6/3600
        return s4-eps, s4
    rows = []
    u = frame @ (np.array([1.,2.,3.])/np.sqrt(14))
    for r in (0.4, 0.8, 1.2):
        lo, hi = interval(r)
        m = response(source,r)
        eigen = np.linalg.eigvalsh(m)
        e_gen = np.linalg.eigvalsh(response(u,r))
        values = []
        for v in (p,qprobe):
            v3 = frame.T @ v
            val = v3 @ m @ v3
            assert np.linalg.norm(m @ v3 - val*v3) < 2e-14
            values.append(float(val))
        assert np.allclose(np.sort(values), eigen[-2:], atol=1e-14, rtol=0)
        for e in (eigen,e_gen):
            assert e[1] >= lo-1e-14 and e[2] <= hi+1e-14
        rows.append(dict(r=r, P_Q_squared=values, speeds=np.sqrt(values).tolist(),
                         speed_split=float(np.sqrt(values[1])-np.sqrt(values[0])),
                         generic_eigenvalues=e_gen.tolist(), interval=[lo,hi],
                         max_speed_split=(hi-lo)/(math.sqrt(hi)+math.sqrt(lo))))
    return dict(root_count=len(w), neutral_cartans=8, monomials=counts,
                normalized_sixth_source_m2=m6, examples=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    out = Path(__file__).with_name('independent_results.json')
    result = evaluate()
    if args.check:
        old = json.loads(out.read_text(encoding='utf8'))
        assert old.keys() == result.keys()
        for key in ('root_count','neutral_cartans','monomials'):
            assert old[key] == result[key]
        np.testing.assert_allclose(old['normalized_sixth_source_m2'], result['normalized_sixth_source_m2'], rtol=0, atol=2e-14)
        assert len(old['examples']) == len(result['examples'])
        for a,b in zip(old['examples'],result['examples']):
            assert a.keys() == b.keys()
            for k in a:
                np.testing.assert_allclose(a[k],b[k],rtol=0,atol=2e-14)
    else:
        out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
