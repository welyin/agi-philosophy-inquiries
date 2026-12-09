"""Local spectroscopy and a finite-time return experiment on two rings with a shared site."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def bonds_to_matrix(bonds, matrices, hopping):
    h = np.zeros((15, 15), dtype=complex)
    for (source, target), mat in zip(bonds, matrices):
        i = slice(3*source, 3*source+3)
        j = slice(3*target, 3*target+3)
        h[j, i] = -hopping * mat
        h[i, j] = h[j, i].conj().T
    return h


def local_amplitude(h, clock):
    e, v = np.linalg.eigh(h)
    return np.dot(np.sum(abs(v[:3])**2, axis=0)/3, np.exp(-1j*clock*e))


def pair(z):
    return [float(z.real), float(z.imag)]


def compute(cfg):
    t = cfg['single_hopping']
    assert json.loads((HERE/cfg['original_single_hop']).read_bytes())['hopping'] == t
    identity = np.eye(3)
    wa = np.diag(np.exp(1j*np.pi*np.array(cfg['loop_eigenphases_in_pi'])))
    rows = {}
    for angle in cfg['theta_in_pi']:
        th = np.pi*angle
        co, si = np.cos(th), np.sin(th)
        v = np.array([[co, 0, -si], [0, 1, 0], [si, 0, co]])
        wb = v @ wa @ v.T
        matrices = [identity, identity, wa, identity, identity, wb]
        h = bonds_to_matrix(cfg['bonds'], matrices, t)
        q = wa + wa.conj().T + wb + wb.conj().T
        np.testing.assert_allclose(np.linalg.eigvalsh(q), [0, 2*(1-co), 2*(1+co)], atol=1e-12)
        for z in (0.23+1.1j, -2.73+0.2j):
            actual = np.linalg.inv(z*np.eye(15)-h)[:3,:3]
            eliminated = (z*z-t*t)*np.linalg.inv(z*(z*z-5*t*t)*identity+t**3*q)
            np.testing.assert_allclose(actual, eliminated, atol=2e-13)
        moments = [float(np.trace(np.linalg.matrix_power(h, k)[:3,:3]).real/3) for k in range(7)]
        np.testing.assert_allclose(moments[6], t**6*(100+8*(1+co*co)/3))
        eigs = np.linalg.eigvalsh(h)
        root = min(np.roots([1, 0, -5, 2*(1+co)]).real)
        assert abs(eigs[0]-t*root) < 1e-10
        values = {str(time): pair(local_amplitude(h, time)) for time in cfg['return_times']}
        reversed_matrices = [*matrices[:-1], wb.conj().T]
        reverse = bonds_to_matrix(cfg['bonds'], reversed_matrices, t)
        np.testing.assert_allclose(eigs, np.linalg.eigvalsh(reverse), atol=1e-12)
        for time in cfg['return_times']:
            np.testing.assert_allclose(values[str(time)], pair(local_amplitude(reverse, time)), atol=1e-12)
        isolated = bonds_to_matrix(cfg['bonds'][3:], matrices[3:], t)
        rows[str(angle)] = {'ground_energy': float(eigs[0]), 'bottom_gap': float(eigs[1]-eigs[0]),
                            'root_moments_through_six': moments, 'root_return_amplitude': values,
                            'ordered_two_loop_interferometer': pair(np.trace(wa @ wb)/3),
                            'ordered_two_loop_with_reversed_second': pair(np.trace(wa @ wb.conj().T)/3),
                            'isolated_second_loop_all_levels_including_disconnected_sites':
                                np.linalg.eigvalsh(isolated).tolist()}
        if 0 < angle < .5:
            rows[str(angle)]['torque_per_radian'] = float(-t*2*si/(3*root**2-5))
    a, b = rows['0'], rows['0.5']
    np.testing.assert_allclose(a['root_moments_through_six'][:6], b['root_moments_through_six'][:6])
    for row in rows.values():
        np.testing.assert_allclose(row['isolated_second_loop_all_levels_including_disconnected_sites'],
                                   a['isolated_second_loop_all_levels_including_disconnected_sites'], atol=1e-12)
    err = cfg['error_contract']
    dh = 4*(err['absolute_hop_error']+t*err['operator_norm_registration_error_per_bond'])+err['loaded_residual_norm']
    dw = 2*(dh+err['readout_energy_halfwidth'])
    work = b['ground_energy']-a['ground_energy']
    np.testing.assert_allclose(work, t*((1+np.sqrt(17))/2-1-np.sqrt(2)))
    assert work > dw
    return {'configurations': rows, 'work_from_parallel_to_orthogonal': work,
            'energy_difference_halfwidth': dw, 'return_quadrature_difference_halfwidth':
                {str(time): 2*(time*dh+(4*t+dh)*err['clock_halfwidth']+
                                err['coherent_path_readout_halfwidth']) for time in cfg['return_times']}}


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k])
    else:
        np.testing.assert_allclose(a, b, rtol=5e-10, atol=3e-11)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--write', action='store_true')
    args = cli.parse_args()
    answer = compute(json.loads((HERE/'inputs.json').read_text(encoding='utf8')))
    p = HERE/'results.json'
    if args.write:
        with p.open('x', encoding='utf8') as f:
            json.dump(answer, f, indent=2, allow_nan=False)
            f.write('\n')
    else:
        compare(answer, json.loads(p.read_text(encoding='utf8')))
        print('2997: shared-site resolvent, time readout, energy and torque checked')
