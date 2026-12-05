"""Finite two-site charge-pair review. Set hbar=kB=1 in the listed units."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])
I = np.eye(2)
Z1, Z2 = np.kron(Z, I), np.kron(I, Z)
M, Q = Z1 + Z2, Z1 - Z2
PERM = np.eye(4)[[0, 2, 1, 3]]


def hamiltonian(j, binding):
    return -j * (np.kron(X, I) + np.kron(I, X)) + binding * (np.eye(4) - Z1 @ Z2) / 2


def data(h, beta):
    e, v = np.linalg.eigh(h)
    p = np.exp(-beta * (e-e[0]))
    return e, v, p / p.sum()


def gibbs(h, beta):
    _, v, p = data(h, beta)
    return (v*p) @ v.conj().T


def evolve(h, t):
    e, v = np.linalg.eigh(h)
    return (v*np.exp(-1j*t*e)) @ v.conj().T


def slope(h, beta, observable, source, *, delay=None, field=.00001):
    def value(field):
        shifted = h - field * source
        if delay is None:
            rho = gibbs(shifted, beta)
        else:
            transfer = evolve(shifted, delay)
            rho = transfer @ gibbs(h, beta) @ transfer.conj().T
        return np.trace(rho @ observable).real
    return (value(field)-value(-field)) / (2*field)


def line_weights(h, beta, observable):
    e, v, p = data(h, beta)
    o = v.conj().T @ observable @ v
    lines = {}
    for i in range(len(e)):
        for k in range(i+1, len(e)):
            delta = e[k] - e[i]
            if abs(o[i,k]) < 1e-10:
                continue
            assert delta > 1e-8
            key = str(round(delta, 8))
            lines[key] = lines.get(key, 0) + 2*(p[i]-p[k])*abs(o[i,k])**2/delta
    return lines


def susceptibility(j, binding, beta):
    h = hamiltonian(j, binding)
    output = {}
    for label, op in [('M', M), ('Q', Q)]:
        weights = line_weights(h, beta, op)
        delays = [np.pi/4, np.pi/2]
        static = sum(weights.values())
        assert abs(static - slope(h, beta, op, op)) < 5e-8
        steps = []
        for t in delays:
            estimate = sum(w*(1-np.cos(float(energy)*t)) for energy,w in weights.items())
            assert abs(estimate-slope(h,beta,op,op,delay=t)) < 5e-8
            steps.append(estimate)
        output[label] = {'static': static, 'spectral_static_contributions':weights,
                         'step_pi_over_4_and_pi_over_2': steps}
        other = Q if label == 'M' else M
        assert abs(slope(h, beta, other, op)) < 1e-8
    return output


def logical_intertwining():
    h = hamiltonian(1., 3.)
    u = evolve(h-.08*Q-.13*M, .7)
    reversed_branch = evolve(h+.08*Q-.13*M, .7)
    logical_reference = np.array([.5, .5j, -.5, .5j])
    motion = np.array([1., 1j, 2j, 1.])/np.sqrt(7)
    full = np.kron(logical_reference, motion).reshape(2, 2, 4)
    work = full.copy()
    instruments = [np.diag(np.diag(Q) == q) for q in [0., 2., -2.]]
    largest = 0.
    for effect in instruments:
        left = effect @ u
        right_on_original_addresses = (PERM @ effect @ PERM) @ reversed_branch
        work[0] = full[0] @ left.T
        work[1] = full[1] @ (PERM @ right_on_original_addresses @ PERM).T
        expected = np.kron(logical_reference, left @ motion).reshape(2,2,4)
        largest = max(largest, float(np.max(np.abs(work - expected))))
    assert largest < 1e-12
    assert np.linalg.norm(PERM @ Q @ PERM + Q) < 1e-12
    return True


def calculate():
    mobile = susceptibility(1., 0., 3.)
    bound = susceptibility(1., 3., 3.)
    h = hamiltonian(1., 3.)
    cold = susceptibility(1., 3., 80.)
    for op, static in [(M, 6.4), (Q, .4)]:
        key = 'M' if op is M else 'Q'
        np.testing.assert_allclose(cold[key]['static'], static, atol=1e-10)
    assert abs(cold['Q']['step_pi_over_4_and_pi_over_2'][1]) < 1e-10
    np.testing.assert_allclose(mobile['Q']['static'], mobile['M']['static'])
    assert 0 < bound['Q']['step_pi_over_4_and_pi_over_2'][1] < .001
    _, v = np.linalg.eigh(h)
    accuracy = []
    # At the blind cold delay, compare a real finite source switch against no source.
    gs = v[:, 0]
    for t in [np.pi/4, np.pi/2]:
        near = evolve(h-.01*Q, t) @ gs
        accuracy.append(float(np.vdot(near, Q @ near).real))
    return {'units':'J=1, hbar=1, signs ±1, normalized position Z=±1',
            'mobile_beta3':mobile, 'bound_U3_beta3':bound, 'bound_cold_beta80':cold,
            'ground_finite_field_Q_h_0.01_at_pi4_pi2':accuracy,
            'encoded_partner_intertwining':logical_intertwining()}


def canonical(obj):
    if isinstance(obj, dict):
        return {k:canonical(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [canonical(v) for v in obj]
    if isinstance(obj,(float,np.floating)):
        return 0. if abs(obj)<1e-12 else float(format(obj,'.10g'))
    return obj


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--check', action='store_true')
    args = cli.parse_args()
    value = canonical(calculate())
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + '\n'
    out = HERE/'independent_results.json'
    if args.check:
        if json.loads(out.read_text(encoding='utf-8')) != value:
            raise SystemExit('Independent result mismatch')
    else:
        out.write_text(text, encoding='utf-8')
    print(hashlib.sha256(text.encode()).hexdigest()[:12])
