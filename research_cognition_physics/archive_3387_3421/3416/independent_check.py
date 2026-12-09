"""Exact work statistics for a physical on-site phase kick in the occupied parity block."""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])


def tensor(a, b, c):
    return np.kron(np.kron(a, b), c)


ALPHA = [tensor(X, I, I), tensor(Z, X, I), tensor(Z, Z, X)]
BETA = tensor(Z, Z, Z)
T = tensor(X, Y, I)
PARITY = [tensor(Z, I, I), tensor(I, Z, I), tensor(I, I, Z)]
FULL = np.eye(8)


def spatial(k, angle):
    return 2*(np.cos(angle)*np.sin(k) - np.sin(angle)*np.sin(3*k))


def slater_weights(energies, orbitals, state):
    coordinates = orbitals.conj().T @ state
    rows = np.array(list(combinations(range(8), 4)))
    return energies[rows].sum(axis=1), abs(np.linalg.det(coordinates[rows]))**2


def report():
    angle = math.atan(4*math.sin(2*math.pi*93/548)**2-3)
    kick = 0.37
    tagged_momentum = np.array([2*math.pi*93/548, 0., 0.])
    k = np.array([0.64, -0.37, 0.16])
    mass = (math.sqrt(5)-1)/2
    occupied = np.linalg.eigh(T)[1][:, 4:]
    records = []
    for tag, momenta in [('generic', k), ('tagged pair', tagged_momentum)]:
        f = spatial(momenta, angle)
        hamiltonian = sum(f[i]*ALPHA[i] for i in range(3)) + mass*BETA
        energies, orbitals = np.linalg.eigh(hamiltonian)
        energy = energies[-1]
        assert np.linalg.norm(hamiltonian@T - T@hamiltonian) < 1e-13
        for axis, parity in enumerate(PARITY):
            before = occupied
            initial_energy = 0.
            if tag == 'tagged pair':
                empty = np.linalg.eigh(T)[1][:, :4]
                filled_vec = np.linalg.eigh(occupied.conj().T @ hamiltonian @ occupied)[1]
                empty_vec = np.linalg.eigh(empty.conj().T @ hamiltonian @ empty)[1]
                before = np.column_stack(((occupied@filled_vec)[:, :3], (empty@empty_vec)[:, 0]))
                initial_energy = -2*energy
            kick_matrix = np.cos(kick)*FULL + 1j*np.sin(kick)*parity
            work, weight = slater_weights(energies, orbitals, kick_matrix@before)
            work = work-initial_energy
            mean = np.dot(work, weight)
            variance = np.dot((work - mean)**2, weight)
            assert abs(weight.sum()-1) < 2e-13
            if tag == 'generic':
                factor = (f[axis]*np.sin(2*kick)/energy)**2 if axis < 2 else 0.
                for time in [0.33, 0.61, 1.3]:
                    expected = (1-factor*np.sin(time*energy)**2)**2
                    assert abs(np.dot(np.exp(1j*time*work), weight) - expected) < 3e-13
                assert abs(variance-4*energy**2*factor) < 5e-13 and abs(mean) < 2e-13
            else:
                expected = 2*(1-np.cos(2*kick))*f[axis]**2/energy
                assert abs(mean - expected) < 2e-13
            records.append({'sample': tag, 'axis': 'xyz'[axis], 'mean': float(mean),
                            'variance': float(variance),
                            'positive_work_probability': float(weight[work > 1e-9].sum()),
                            'negative_work_probability': float(weight[work < -1e-9].sum())})
    sizes = [548, 8, 8]
    by_axis = []
    for axis, length in enumerate(sizes):
        momenta = 2*np.pi*np.arange(-length//4, length//2-length//4)/length
        f = spatial(momenta, angle)
        variance_density = 2*np.mean(f**2)*np.sin(2*kick)**2 if axis < 2 else 0.
        expected = 4*np.sin(2*kick)**2 if axis < 2 else 0.
        assert abs(variance_density-expected) < 1e-13
        by_axis.append(float(variance_density))
    return {'phase_pulse': kick, 'angle': angle, 'sites': int(np.prod(sizes)),
            'background_variance_per_site_xyz': by_axis, 'finite_slater': records}


def near(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(near(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(near(x, y) for x, y in zip(a, b))
    if isinstance(a, str):
        return a == b
    return math.isclose(a, b, abs_tol=1e-11, rel_tol=1e-10)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    path = HERE/'independent_results.json'
    data = report()
    if parser.parse_args().check:
        assert near(data, json.loads(path.read_text(encoding='utf8')))
        print('3416 full Slater work distribution and directional test passed.')
    else:
        path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf8')
