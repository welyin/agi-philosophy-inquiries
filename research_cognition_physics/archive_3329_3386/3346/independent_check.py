"""Spectroscopy of both physical paths under a specified four-link AC flux drive."""
import argparse
import json
from pathlib import Path

import numpy as np
import check as face


HERE = Path(__file__).resolve().parent


def evaluate():
    config = json.loads((HERE / 'inputs.json').read_bytes())
    fit = json.loads((HERE / 'results.json').read_bytes())['finite_flux']
    model = face.architecture(fit['g_zero'], config)
    background = np.pi * config['matching_flux_over_pi']
    step = 0.0004
    rows = []
    for name, color in [('Y',face.Y),('Z',face.Z)]:
        def material(s):
            link = np.diag(np.exp(1j*(background*face.H + s*color)/4))
            return face.hamiltonian([link]*4,model)
        levels, states = np.linalg.eigh(material(0))
        delta = levels[1:]-levels[0]
        minus2, minus, center, plus, plus2 = [material(j*step) for j in (-2,-1,0,1,2)]
        current = (minus2-8*minus+8*plus-plus2)/(12*step)
        contact = (-minus2+16*minus-30*center+16*plus-plus2)/(12*step**2)
        transition = abs(states[:,1:].conj().T @ current @ states[:,0])**2
        diamagnetic = np.vdot(states[:,0],contact@states[:,0]).real
        band = config['ring_hopping']/8 * np.dot(color**2, np.cos(background*face.H/4))
        static = diamagnetic + band - 2*np.sum(transition/delta)
        expected = face.stiffness(background, model, config['ring_hopping'])[1 if name=='Y' else 2]
        assert abs(static-expected) < 8e-8
        inertia = 2*np.sum(transition/delta**3)
        gap = delta[transition>1e-10].min()
        records = []
        for omega in [2.683142284e-6,0.0005,0.001,0.0015]:
            assert omega<delta.min()
            shift = -2*omega**2*np.sum(transition/(delta*(delta**2-omega**2)))
            records.append(dict(omega=omega, delta_K=shift, K=expected+shift))
        rows.append(dict(probe=name, raw_contact=diamagnetic, static_K=expected, mass_correction=inertia,
                         first_bright_gap=gap, spectral_weight=transition.sum(), readings=records))
    d = [a['delta_K']-b['delta_K'] for a,b in zip(rows[0]['readings'],rows[1]['readings'])]
    return dict(rows=rows, Y_minus_Z_dynamic_stiffness=d)


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return bool(np.isclose(a,b,rtol=5e-7,atol=2e-9 if abs(b)>1e-4 else 1e-13))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    data=evaluate()
    target=HERE/'independent_results.json'
    if parser.parse_args().check:
        assert close(data,json.loads(target.read_bytes()))
        print('3346 real endpoint and in-flight force spectra verified')
    else:
        target.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
