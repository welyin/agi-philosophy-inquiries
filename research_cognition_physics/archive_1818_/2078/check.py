"""Oriented package current in the full finite three-station Gibbs state."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def model(sign, gap, hopping, flux):
    h = np.zeros((27, 27), dtype=complex)
    observables = []
    vectors = []
    for site in range(3):
        v = np.diag([1., 1., np.exp(sign * 2j*np.pi*site/3)]).flatten() / np.sqrt(3)
        vectors.append(v)
        src = slice(9*site, 9*(site+1))
        dest_site = (site + 1) % 3
        dst = slice(9*dest_site, 9*(dest_site+1))
        h[src,src] -= gap * np.outer(v,v.conj())
        forward = np.zeros_like(h)
        forward[dst, src] = np.exp(1j*flux/3) * np.eye(9)
        h -= hopping * (forward + forward.conj().T)
        observables.append(1j*(forward-forward.conj().T))
    overlap = [np.vdot(vectors[j], vectors[(j+1)%3]) for j in range(3)]
    assert np.allclose(np.abs(overlap)**2, 1/3)
    return h, observables, np.prod(overlap)


def thermal(h, beta):
    energies, rays = np.linalg.eigh(h)
    raw = np.exp(-beta * (energies - energies[0]))
    p = raw / raw.sum()
    f = energies[0] - np.log(raw.sum()) / beta
    return energies, (rays*p) @ rays.conj().T, f


def compute():
    cfg = json.loads((HERE/'inputs.json').read_bytes())
    g, t = cfg['bond_gap'], cfg['hopping_energy']
    h, obs, triple = model(1, g, t, 0.)
    mirror, _, reverse_triple = model(-1, g, t, 0.)
    assert np.allclose(h.conj(), mirror) and np.isclose(triple.conj(),reverse_triple)
    assert np.isclose(triple,1j/(3*np.sqrt(3)))
    current = t * sum(obs)/3
    # d/d(phi) Tr H^n = -n Tr H^(n-1) J, with J=-dH/dphi.
    for power in range(1,7):
        moment = -power * np.trace(np.linalg.matrix_power(h,power-1)@current).real
        target = 12*g**3*t**3*triple.imag if power==6 else 0
        assert abs(moment-target)<1e-8
    out = []
    for beta in cfg['inverse_temperatures']:
        e, rho, f = thermal(h, beta)
        eig_m, rho_m, f_m = thermal(mirror,beta)
        edge = np.array([np.trace(rho@a).real for a in obs])
        edge_m = np.array([np.trace(rho_m@a).real for a in obs])
        assert np.allclose(e,eig_m) and np.isclose(f,f_m) and np.allclose(edge,-edge_m)
        assert np.allclose(edge,edge[0])
        occupations = [np.trace(rho[9*j:9*(j+1),9*j:9*(j+1)]).real for j in range(3)]
        assert np.allclose(occupations,1/3)
        step = 1e-5
        f_plus = thermal(model(1,g,t,step)[0],beta)[-1]
        f_minus = thermal(model(1,g,t,-step)[0],beta)[-1]
        assert abs(-(f_plus-f_minus)/(2*step) - t*edge[0]) < 1e-8
        measure = [1/3+edge[0]/2,1/3-edge[0]/2,1/3]
        assert np.allclose(np.sum(measure), 1.)
        out.append(dict(beta=beta, free_energy=float(round(f,10)),
                        edge_difference=float(round(edge[0],10)),
                        forward_orientation_ports=np.round(measure,10).tolist()))
    return {'Bargmann_real_imag':[0.,round(float(triple.imag),12)],
            'sixth_trace_derivative':round(float(12*g**3*t**3*triple.imag),10),
            'hbar_current_over_beta_fifth_at_zero_beta':round(float(g**3*t**3*triple.imag/1620),12),
            'zero_flux':out}


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    result = json.dumps(compute(),indent=2)
    path = HERE/'results.json'
    if parser.parse_args().check:
        assert json.loads(path.read_bytes())==json.loads(result)
    else:
        path.write_text(result+'\n',encoding='utf8')
    print(hashlib.sha256(result.encode()).hexdigest()[:12])
