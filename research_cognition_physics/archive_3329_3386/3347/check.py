"""Compare two root directions using one filled 27-flavor quantum ring."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PAIRS = list(itertools.combinations(range(4), 2))


def weights():
    e = np.eye(4)
    exterior = [e[i] + e[j] for i, j in PAIRS]
    return np.vstack([e, e, -e, -e, exterior, np.zeros((5,4))])


def representation(u):
    wedge = np.array([[u[i,k]*u[j,l] - u[i,l]*u[j,k] for k,l in PAIRS] for i,j in PAIRS])
    full = np.zeros((27,27), complex)
    start = 0
    for sector in [u, u, u.conj(), u.conj(), wedge, np.eye(5)]:
        end = start + len(sector)
        full[start:end,start:end] = sector
        start = end
    return full


def unitaries(seed):
    rng = np.random.default_rng(seed)
    colors = []
    for _ in range(4):
        q, _ = np.linalg.qr(rng.normal(size=(4,4)) + 1j*rng.normal(size=(4,4)))
        q[:,0] /= np.linalg.det(q)
        colors.append(q)
    return colors


def physical_ring(flux, frames, gain):
    size = len(frames) * 27
    hop = np.zeros((size,size), complex)
    for i, current in enumerate(frames):
        j = (i+1) % 4
        phase = np.diag(np.exp(1j*flux)) if i==3 else np.eye(4)
        edge = -gain * representation(current @ phase @ frames[j].conj().T)
        rows, cols = slice(i*27,(i+1)*27), slice(j*27,(j+1)*27)
        hop[rows,cols], hop[cols,rows] = edge, edge.conj().T
    levels = np.linalg.eigvalsh(hop)
    return levels[:27].sum(), levels[27]-levels[26]


def calculate(data):
    w = weights()
    gain = data['gain']
    frames = unitaries(data['basis_seed'])
    probes = [[np.array([1,1,-1,-1])/2, np.array([0,0,1,-1])/np.sqrt(2)],
              [np.array([0,1,-1,0])/np.sqrt(2), np.array([1,1,1,-3])/np.sqrt(12)]]
    rows = []
    for i, direction in enumerate(np.asarray(data['sources'])):
        basis = np.array([*probes[i], direction/np.linalg.norm(direction)]).T
        tprobe = w @ basis
        assert np.allclose(tprobe.T @ tprobe, 6*np.eye(3))
        for h in np.pi*np.array(data['h_radians_over_pi']):
            angles = h*(w @ direction)
            assert max(abs(angles)) < np.pi
            actual, gap = physical_ring(h*direction, frames, gain)
            predicted = -2*gain*np.cos(angles/4).sum()
            assert abs(predicted-actual) < 1e-11
            mass_matrix = tprobe.T @ (np.cos(angles[:,None]/4)*tprobe) / 6
            assert np.max(abs(mass_matrix-np.diag(np.diag(mass_matrix)))) < 1e-12
            normalized = np.diag(mass_matrix)
            expected = (np.array([(2+np.cos(h/4))/3]*2) if i==0 else
                        np.array([np.cos(h/4),(3+2*np.cos(h/4)+np.cos(h/2))/6]))
            assert np.allclose(expected,normalized[:2])
            clock = 2*gain
            k = 2*np.pi*data['mode']/data['sites']
            frequency = 2*np.sin(k/2)*np.sqrt(gain*6/(8*data['inertia']))*np.sqrt(normalized[:2])
            rows.append(dict(source=i+1,h=h, filled_energy=actual, support_dE_dh=gain/2*((w@direction)@np.sin(angles/4)),
                             first_empty_minus_last_filled=gap, speeds_over_flat=np.sqrt(normalized).tolist(),
                             clock_periods_per_wave_period=(clock/frequency).tolist()))
    h = np.pi/6
    calibration = []
    for relative in data['tau_six_relative']:
        sector = np.ones(27)
        sector[16:22] = relative
        y, z = probes[0]
        def speed(p):
            return np.sqrt(np.dot(sector*(w@p)**2, np.cos(h*(w@np.array(data['sources'][0]))/4)) /
                           np.dot(sector,(w@p)**2))
        calibration.append([relative,speed(y),speed(z),speed(y)/speed(z)])
    return dict(weak_source_rows=rows, split_six_control=calibration)


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    return bool(np.isclose(x,y,rtol=2e-10,atol=1e-12))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    result=calculate(json.loads((HERE/'inputs.json').read_bytes()))
    path=HERE/'results.json'
    if parser.parse_args().check:
        assert close(result,json.loads(path.read_bytes()))
        print('3347 filled ring, unchanged clock, second source and unequal transport verified')
    else:
        path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
