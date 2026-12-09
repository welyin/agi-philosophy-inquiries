"""Weak-potential interferometry of two always-on equal exchange bonds, after writing."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def swap(a, b):
    states = list(itertools.product(range(2), repeat=3))
    p = np.zeros((8,8))
    for k, state in enumerate(states):
        state = list(state)
        state[a], state[b] = state[b], state[a]
        p[states.index(tuple(state)),k] = 1
    return p


def unitary(h, time):
    e, v = np.linalg.eigh(h)
    return (v*np.exp(-1j*time*e)) @ v.conj().T


def calculate():
    one = np.eye(8)
    aw, ab = (.5*swap(0, j)-.25*one for j in (1,2))
    ps = .25*one-aw
    rho0 = ((5/6)*ps+(one-ps)/18)/2
    h = aw+ab
    w = unitary(h-swap(1, 2)/16, 4*np.pi)
    delta = w @ rho0 @ w.conj().T-rho0
    # Comparisons at equal elapsed time. The unloaded history has returned to rho0.
    assert np.allclose(unitary(h,4*np.pi),one)
    band_gc = .5*(aw-ab)
    scale = np.linalg.norm(band_gc, 2)
    assert abs(scale-np.sqrt(3)/4) < 1e-12
    windows = {}
    for size in (.5, 1., 1.5, 2.):
        s = np.pi*size
        ref = unitary(h,s)
        amt = np.trace(aw @ ref @ delta @ ref.conj().T).real
        np.testing.assert_allclose(amt,7/24*(np.cos(s)+np.sin(s)),atol=1e-12)
        exact = -7/24*(np.sin(s)+1-np.cos(s))
        eps = .02
        row = {}
        for eta in (-eps, eps):
            dy = np.trace(ref.conj().T @ unitary(h+eta*band_gc,s) @ delta)
            assert abs(dy-1j*eta*exact) <= (s*eta*scale)**2+1e-13
            row[str(eta)] = [float(dy.real),float(dy.imag)]
        linear_response = (row[str(eps)][1]-row[str(-eps)][1])/(2*eps)
        cubic_error = eps**2*(s*scale)**3/3
        assert abs(linear_response-exact) <= cubic_error+1e-12
        uniform = np.trace(ref.conj().T @ unitary((1+eps)*h,s) @ delta)
        assert abs(uniform)<1e-12
        windows[str(size)] = {'aw_energy_difference_in_J':float(amt),'linear_imaginary_response':float(exact),
                              'dimensionless_potential_tests':row,'central_slope':float(linear_response),
                              'central_slope_truncation_bound':float(cubic_error)}
    # Numerical illustration, not measured exchange-matter gravity data.
    gradient_factor=9.81*.01/299792458**2
    return {'windows_in_pi_hbar_over_J':windows,'one_cm_earth_dimensionless_lapse':gradient_factor,
            'quarter_window_interferometer_difference_at_one_cm':float(-7/12*gradient_factor)}


def compare(a,b):
    if isinstance(a, dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,atol=2e-12,rtol=2e-10)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--write',action='store_true')
    args=cli.parse_args()
    out=calculate()
    p=HERE/'tidal_window_results.json'
    if args.write:
        with p.open('x',encoding='utf8') as f:
            json.dump(out,f,indent=2,allow_nan=False)
            f.write('\n')
    else:
        compare(out,json.loads(p.read_bytes()))
        print('3003: equal-clock weak-potential windows, uniform null and finite angle tests passed')
