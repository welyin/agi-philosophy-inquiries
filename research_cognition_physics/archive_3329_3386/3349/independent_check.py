"""Soft magnetic vacuum response from one-loop proper time, in units alpha/(2 pi)."""
import argparse
from fractions import Fraction
import json
from math import factorial
from pathlib import Path

import numpy as np


def magnetic_series(spin, order=11):
    denominator = [Fraction(1, factorial(2*j+1)) for j in range(order+1)]
    result = []
    for j in range(order+1):
        numerator = Fraction(1, factorial(2*j)) if spin else Fraction(int(j == 0))
        result.append(numerator-sum(denominator[l]*result[j-l] for l in range(1,j+1)))
    return result


def coefficients(spin, order=6):
    a = magnetic_series(spin, order+1)
    k = Fraction(-1) if spin else Fraction(1,2)
    return [[k*factorial(2*j-1)*((j+1)*a[j+1]-a[1]*a[j]),
             k*factorial(2*j-1)*2*(j+1)*j*a[j+1]] for j in range(1,order+1)]


def response(spin, beta, nodes, weights):
    z = nodes*beta
    small = z < 0.35
    kernel = np.zeros((2, len(z)))
    a = magnetic_series(spin)
    k = -1. if spin else .5
    for j in range(1,len(a)-1):
        kernel[0,small] += k*float((j+1)*a[j+1]-a[1]*a[j])*z[small]**(2*j)
        kernel[1,small] += k*float(2*(j+1)*j*a[j+1])*z[small]**(2*j)
    v = z[~small]
    c = 1/np.tanh(v)
    s = 1/np.sinh(v)
    if spin:
        A, deriv, second = v*c, c-v*s*s, 2*s*s*(v*c-1)
    else:
        A, deriv, second = v*s, s*(1-v*c), s*(v*(1+2*s*s)-2*c)
    kernel[0,~small] = k/2*(deriv/v-2*float(a[1])*A)
    kernel[1,~small] = k/2*(second-deriv/v)
    return (kernel/nodes) @ weights


def compute():
    c_spin, c_scalar = coefficients(True), coefficients(False)
    mixed = [[s+2*t for s,t in zip(cs,ct)] for cs,ct in zip(c_spin,c_scalar)]
    assert c_spin[0] == [Fraction(7,45),Fraction(4,45)]
    assert mixed[0] == [Fraction(1,6)]*2 and mixed[1][0] != mixed[1][1]
    lag = np.polynomial.laguerre.laggauss(64)
    v,w = np.polynomial.legendre.leggauss(180)
    u = 25*(v+1)
    direct = u, 25*w*np.exp(-u)
    rows = []
    for b in (.02,.1,.25):
        spin, scalar = [response(kind,b,*lag) for kind in (True,False)]
        comp = spin+2*scalar
        for kind, dest in [(True,spin),(False,scalar)]:
            np.testing.assert_allclose(response(kind,b,*direct), dest, atol=3e-14,rtol=1e-11)
        # Compare the analytically positive combined kernel on an independent quadrature.
        t = u*b/2
        v = np.tanh(t)
        combined = ((t/v)**2*(1-2*v*v/3+v**4)-1)/(2*t/v)
        signed_integral = float(np.dot(direct[1], combined/u))
        assert abs(signed_integral-(comp[0]-comp[1])) < 2e-14
        quartic = float(mixed[1][0]-mixed[1][1])*b**4
        if b == .02:
            assert abs((comp[0]-comp[1])/quartic-1) < .01
        rows.append(dict(B_over_Bc=b,dirac=spin.tolist(),dirac_two_scalar=comp.tolist(),
                         mixed_splitting=float(comp[0]-comp[1]),quartic_term=quartic))
    return dict(coefficients_order='parallel, perpendicular; powers x^2, x^4, x^6',
                dirac=[[str(x) for x in row] for row in c_spin[:3]],
                complex_scalar=[[str(x) for x in row] for row in c_scalar[:3]],
                mixed=[[str(x) for x in row] for row in mixed[:3]],
                mixed_x4_split=str(mixed[1][0]-mixed[1][1]), proper_time_rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    out = Path(__file__).with_name('independent_results.json')
    result = compute()
    if args.check:
        expected = json.loads(out.read_text(encoding='utf8'))
        assert result.keys() == expected.keys()
        for key in result.keys()-{'proper_time_rows'}:
            assert expected[key] == result[key]
        assert len(expected['proper_time_rows']) == len(result['proper_time_rows'])
        for a,b in zip(result['proper_time_rows'],expected['proper_time_rows']):
            assert a.keys() == b.keys()
            for k in a:
                np.testing.assert_allclose(a[k], b[k],rtol=1e-10,atol=2e-14)
    else:
        out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
