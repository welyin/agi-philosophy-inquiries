"""Finite exchange-written spin ensemble coupled to one seam of the two-loop experiment."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def ring(hops, left, right):
    d = left.shape[0]
    h = np.zeros((5*d, 5*d), complex)
    for (a, b), w in zip(hops, [np.eye(d), np.eye(d), left, np.eye(d), np.eye(d), right]):
        sa, sb = slice(d*a, d*(a+1)), slice(d*b, d*(b+1))
        h[sb, sa] = -w
        h[sa, sb] = -w.conj().T
    return h


def root_diagonals(h, time, d):
    e, v = np.linalg.eigh(h)
    weight = abs(v[:d, :])**2
    return weight @ np.exp(-1j*time*e), weight @ e**6


def block_response(n, cfg, edges):
    phase = np.exp(1j*np.pi*cfg['phase_in_pi'])
    time = cfg['time_in_hbar_over_t']
    amp_2, moment_2 = root_diagonals(ring(edges, np.array([[-1j]]), np.array([[-1j]])), time, 1)
    amps = np.full(n+1, amp_2[0], dtype=complex)
    moment = np.full(n+1, moment_2[0])
    for m in range(n+2):
        # Total number of color-3 excitations, including the test signal.
        signal = [v for v in (0, 1) if 0 <= m-v <= n]
        d = len(signal)
        coeff = np.sqrt([((n+1-m) if v==0 else m)/(n+1) for v in signal])
        proj = np.outer(coeff, coeff)
        right = np.eye(d)+(phase-1)*proj
        left = np.diag([1j if v==0 else 1 for v in signal])
        assert np.allclose(right @ right.conj().T, np.eye(d))
        values, m6 = root_diagonals(ring(edges, left, right), time, d)
        for k, v in enumerate(signal):
            amps[m-v] += values[k]
            moment[m-v] += m6[k]
    moment /= 3
    j = np.arange(n+1)
    expected = 100+(4/3)*(1+n/(n+1)+2*(n-j)/(n+1))
    np.testing.assert_allclose(moment, expected, atol=3e-10)
    return amps/3, moment


def advance(pop, p):
    shifted = np.zeros_like(pop)
    shifted[1:] = pop[:-1]*p[:-1]
    return (1-p)*pop+shifted


def calculate(cfg):
    graph = json.loads((HERE/cfg['baseline']).read_bytes())
    phase = np.pi*cfg['phase_in_pi']
    rows = {}
    for n in cfg['sizes']:
        j = np.arange(n+1)
        p = 4*np.sin(phase/2)**2*(n-j)*(j+1)/(n+1)**2
        mean_wait = np.sum(1/p[:-1])
        np.testing.assert_allclose(mean_wait, (n+1)*sum(1/x for x in range(1, n+1))/(2*np.sin(phase/2)**2))
        amps, moment = block_response(n, cfg, graph['bonds'])
        pop = np.zeros(n+1)
        pop[0] = 1
        settings = {}
        threshold = None
        k = 0
        while threshold is None or k <= max(cfg['write_counts']):
            if threshold is None and pop[-1] >= 1-cfg['target_failure']:
                threshold = k
            if k in cfg['write_counts']:
                z = pop @ amps
                settings[str(k)] = {'program_mean_new_color': float(pop@j), 'all_new_color_probability': float(pop[-1]),
                                    'next_writer_deposits_probability': float(pop@p),
                                    'root_return_quadratures': [float(z.real), float(z.imag)],
                                    'sixth_root_moment': float(pop@moment)}
            pop = advance(pop, p)
            assert abs(np.sum(pop)-1) < 3e-13
            k += 1
        rows[str(n)] = {'writes_until_target_fidelity': threshold, 'mean_writes_to_absorption': mean_wait,
                        'first_read_change_if_signal_orthogonal_to_polarized_program': float(p[0]),
                        'settings': settings}
    max_k = max(cfg['write_counts'])
    half = (2*max_k*cfg['per_write_isometry_error']+
            cfg['time_in_hbar_over_t']*cfg['loaded_read_operator_norm_error']+
            (4+cfg['loaded_read_operator_norm_error'])*cfg['clock_error']+
            cfg['prep_and_reference_visibility_halfwidth']+cfg['statistical_halfwidth'])
    x0, x80 = (rows['8']['settings'][s]['root_return_quadratures'][0] for s in ('0', '80'))
    assert abs(x80-x0) > 2*half
    return {'sizes': rows, 'per_quadrature_worst_halfwidth_through_last_window': half}


def check(a, b):
    if isinstance(a, dict):
        assert a.keys()==b.keys()
        for k in a:
            check(a[k], b[k])
    else:
        np.testing.assert_allclose(a, b, atol=4e-11, rtol=2e-10)


if __name__ == '__main__':
    cli=argparse.ArgumentParser()
    modes=cli.add_mutually_exclusive_group(required=True)
    modes.add_argument('--write', action='store_true')
    modes.add_argument('--check', action='store_true')
    args=cli.parse_args()
    answer=calculate(json.loads((HERE/'inputs.json').read_text(encoding='utf8')))
    p=HERE/'results.json'
    if args.write:
        with p.open('x',encoding='utf8') as f:
            json.dump(answer,f,indent=2,allow_nan=False)
            f.write('\n')
    else:
        check(answer,json.loads(p.read_bytes()))
        print('3000: finite direction writing, exact graph response and supply checked')
