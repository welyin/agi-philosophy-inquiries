"""Thermal force and total reversible heat of the clamped qutrit-pair dimer."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def direct(theta, beta, gap, hopping):
    first = np.eye(3).flatten() / np.sqrt(3)
    phases = np.exp(1j * np.array([theta, -theta, 0.0]))
    last = np.diag(phases).flatten() / np.sqrt(3)
    derivative = np.diag(1j * np.array([1, -1, 0]) * phases).flatten() / np.sqrt(3)
    outer = lambda a, b: np.outer(a, b.conj())
    link = -hopping * np.eye(9)
    h = np.block([[-gap * outer(first, first), link],
                  [link, -gap * outer(last, last)]])
    e, vectors = np.linalg.eigh(h)
    w = np.exp(-beta * e)
    rho = (vectors * (w / w.sum())) @ vectors.conj().T
    f = -np.log(w.sum()) / beta
    u = np.dot(w, e) / w.sum()
    torque = gap * np.trace(rho[9:, 9:] @
                            (outer(derivative, last) + outer(last, derivative))).real
    assert abs(np.trace(rho[9:, 9:]).real - 0.5) < 1e-12
    return np.array([f, u, beta * (u-f), torque])


def partition(theta, beta, gap, hopping):
    s = abs((1 + 2*np.cos(theta)) / 3)
    radii = np.sqrt(np.maximum(0, gap**2 + 4*hopping**2 +
                               np.array([-1, 1]) * 4*gap*hopping*s))
    return (14*np.cosh(beta*hopping) +
            2*np.exp(beta*gap/2) * np.cosh(beta*radii/2).sum())


def compute():
    gap, hopping, beta = 3., 1., 1.5
    initial, mid, final = 2*np.pi/3, np.pi/3, 0.
    values = {}
    for name, theta in [('orthogonal', initial), ('holdout', mid), ('aligned', final)]:
        vector = direct(theta, beta, gap, hopping)
        assert abs(vector[0] + np.log(partition(theta, beta, gap, hopping))/beta) < 1e-12
        step = 1e-5
        fd = (np.log(partition(theta+step,beta,gap,hopping)) -
              np.log(partition(theta-step,beta,gap,hopping))) / (2*step*beta)
        assert abs(fd-vector[3]) < 2e-9
        values[name] = dict(zip(['F','U','S_over_kB','torque'], np.round(vector,10).tolist()))
    w, du, ds, _ = direct(final,beta,gap,hopping) - direct(initial,beta,gap,hopping)
    assert abs(du - w - ds/beta)<1e-12 and w<0
    assert np.isclose(partition(initial, beta, gap, 0.), partition(final, beta, gap, 0.))
    return {'energy_unit':'t', 'g':gap, 't':hopping, 'beta':beta,
            'theta_initial_middle_final':[float(round(x,10)) for x in (initial,mid,final)],
            'Gibbs':values, 'reversible_orthogonal_to_aligned':{
              'work_on_package':round(float(w),10),'heat_into_package':round(float(ds/beta),10),
              'change_in_energy':round(float(du),10)},
            'high_temperature_leading_F_aligned_minus_orthogonal_over_beta_cubed':
                round(-gap**2*hopping**2/108,10)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    result = json.dumps(compute(), indent=2)
    path = HERE / 'independent_results.json'
    if parser.parse_args().check:
        assert json.loads(path.read_bytes()) == json.loads(result)
    else:
        path.write_text(result+'\n', encoding='utf8')
    print(hashlib.sha256(result.encode()).hexdigest()[:12])
