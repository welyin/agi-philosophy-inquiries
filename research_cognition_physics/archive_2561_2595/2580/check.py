"""Six-piece swap receipt for a calibrated three-piece sector on C^3 x C^2."""
from itertools import combinations, product
from pathlib import Path
import argparse
import json
import numpy as np

BASE = Path(__file__).resolve().parent
TRIPLES = list(combinations(range(6), 3))
ID = np.eye(6)
EPS = 3e-10


def wedge_columns(columns):
    return np.array([np.linalg.det(columns[list(t), :]) for t in TRIPLES])


def wedge3(matrix):
    return np.stack([wedge_columns(matrix[:, t]) for t in TRIPLES], axis=1)


def additive_lift(matrix):
    lift = np.zeros((20, 20), dtype=complex)
    for j, t in enumerate(TRIPLES):
        for pos, site in enumerate(t):
            columns = ID[:, t].astype(complex)
            columns[:, pos] = matrix[:, site]
            lift[:, j] += wedge_columns(columns)
    return lift


def sector():
    cols = np.zeros((20, 4))
    for weak in product(range(2), repeat=3):
        t = tuple(2 * color + label for color, label in enumerate(weak))
        cols[TRIPLES.index(t), sum(weak)] = 1
    cols /= np.linalg.norm(cols, axis=0)
    return cols @ cols.T


def hermitian_function(matrix, function):
    val, vec = np.linalg.eigh(matrix)
    return (vec * function(val)) @ vec.conj().T


def isolated_gibbs(h, beta):
    weight = hermitian_function(h, lambda x: np.exp(-beta*x))
    return weight / np.trace(weight)


def interaction(h):
    h4 = h.reshape(3, 2, 3, 2)
    local = np.kron(np.trace(h4, axis1=1, axis2=3)/2, np.eye(2))
    local += np.kron(np.eye(3), np.trace(h4, axis1=0, axis2=2)/3)
    return h - local + np.trace(h) * ID / 6


def measure(h, beta):
    rho = isolated_gibbs(h, beta)
    proj = sector()
    rest = np.eye(20) - proj
    triple = wedge3(rho)
    leak = np.linalg.norm(rest @ triple @ proj)**2
    mixed = (np.trace(proj @ triple)*np.trace(rest @ triple)).real
    freq = np.array([mixed+leak, mixed-leak])
    swap = np.eye(400).reshape(20, 20, 400).transpose(1, 0, 2).reshape(400, 400)
    unordered = np.kron(proj,rest) + np.kron(rest,proj)
    joint = np.kron(triple,triple)
    weights = np.einsum('ij,ji->',unordered,joint).real
    signed = np.einsum('ij,ji->',unordered @ swap,joint).real
    direct = (weights + np.array([signed,-signed]))/2
    assert np.max(abs(freq-direct)) < EPS
    hint = np.linalg.norm(interaction(h))
    off = np.linalg.norm(rest @ additive_lift(h) @ proj)
    assert abs(off**2 - 4*hint**2/3) < EPS
    minr, maxr = np.linalg.eigvalsh(triple)[[0,-1]]
    bounds = np.sqrt(3*leak)/(2*abs(beta)*np.array([maxr,minr]))
    assert bounds[0]-EPS <= hint <= bounds[1]+EPS
    return dict(plus=float(freq[0]), minus=float(freq[1]), leak=float(leak),
                root=float(np.linalg.det(rho).real), interaction_hs=float(hint),
                interaction_interval=bounds.tolist(), wedge_min=float(minr),
                wedge_max=float(maxr))


def run():
    spec = json.loads((BASE/'inputs.json').read_text(encoding='utf-8'))
    h = -np.diag(np.log(np.array(spec['weights']) / sum(spec['weights'])))
    perm = spec['iso_spectral_order']
    other = h[np.ix_(perm,perm)]
    gen = np.random.default_rng(spec['seed'])
    raw = gen.normal(size=(6,6)) + 1j*gen.normal(size=(6,6))
    random_h = (raw + raw.conj().T)/5
    cases = {key:measure(model,spec['beta']) for key,model in
             [('factor',h),('permuted',other),('complex',random_h)]}
    assert cases['factor']['leak'] < 1e-28 and cases['permuted']['leak'] > 1e-11
    assert abs(cases['factor']['root']-cases['permuted']['root']) < EPS
    assert cases['complex']['leak'] > 1e-11
    cold = measure(h,spec['holdout_beta'])
    ratio = spec['holdout_beta']/spec['beta']
    factor_dets = []
    warm = isolated_gibbs(h,spec['beta']).reshape(3,2,3,2)
    marginals = (np.trace(warm, axis1=1, axis2=3), np.trace(warm, axis1=0, axis2=2))
    for reduced in marginals:
        v = np.linalg.eigvalsh(reduced)
        powered = np.array(v,dtype=float)**ratio
        factor_dets.append(float(np.prod(powered/powered.sum())))
    prediction = factor_dets[0]**2 * factor_dets[1]**3
    assert abs(cold['root']-prediction) < 1e-16
    def rounded(item):
        if isinstance(item, dict):
            return {k:rounded(v) for k,v in item.items()}
        if isinstance(item,list):
            return [rounded(v) for v in item]
        return 0.0 if abs(item)<1e-16 else float(f'{item:.10g}')
    return rounded(dict(cases=cases, second_temperature=dict(
        computed_root=cold['root'], predicted_from_marginal_spectra=prediction)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    filename = BASE/'results.json'
    result = run()
    if args.check:
        assert result == json.loads(filename.read_text(encoding='utf-8'))
    else:
        filename.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('2580 main verified')
