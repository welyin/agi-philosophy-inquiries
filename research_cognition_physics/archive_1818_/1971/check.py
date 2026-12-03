"""Coherently reuse an unlabelled charge reference in the two-stage birth model."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
EYE = np.eye(2)
PLUS = np.ones(2)/math.sqrt(2)
MINUS = np.array([1., -1.])/math.sqrt(2)


def exchange(first, second):
    return np.outer(first, second.conj())+np.outer(second, first.conj())


def physical_pair(router):
    basis = np.eye(8)
    direct = basis[:, [0, 4]]
    h = router['product'](router['P0'],router['X'],router['I'])
    h += router['product'](router['P1'],router['I'],router['X'])
    transfer = router['evolve'](h, math.pi/2)
    # The full two-code flip is an independently granted controlled operation.
    flip = transfer @ router['product'](router['X'],router['I'],router['I']) @ transfer.conj().T
    code = transfer @ direct
    assert np.allclose(flip @ code, code[:, ::-1])
    return code, flip


def analyse(pulse):
    # Energy omega throughout: two one-excitation sites or two separate pair registers.
    e = np.eye(4)
    bright, dark = (e[0]+e[1])/math.sqrt(2), (e[0]-e[1])/math.sqrt(2)
    return pulse(exchange(e[3],dark)) @ pulse(exchange(e[2],bright))


def calculate(data):
    emitter = runpy.run_path(str(HERE/data['first_source']))
    router = runpy.run_path(str(HERE/data['carrier_router']))
    pulse = emitter['pulse']
    code, flip = physical_pair(router)
    decoder = analyse(pulse)
    signs = data['sign_order']
    def run(s, r, candidate, return_sign=1, apply_flip=True):
        gamma = emitter['emission'](s,r)
        out = np.zeros((8, 2), dtype=complex)
        for j, q in enumerate(signs):
            # Actual charge-odd resonant absorption, not conditional arithmetic on signs.
            e = np.eye(4)
            h = r*return_sign*exchange(e[2],e[0]) + q*exchange(e[3],e[1])
            excited = pulse(h) @ np.r_[gamma,[0,0]]
            assert np.linalg.norm(excited[:2]) < 1e-12
            flags = decoder @ np.r_[excited[2:],[0,0]]
            assert np.linalg.norm(flags[:2]) < 1e-12
            out[:,0] += candidate[j]*flags[2]*((flip @ code[:,j]) if apply_flip else code[:,j])
            out[:,1] += candidate[j]*flags[3]*code[:,j]
        return out

    # All four columns preserve s, r, hence these checks allow any external purification.
    error = 0.
    reference_independence = 0.
    dark_error = 0.
    for i, s in enumerate(signs):
        for r in signs:
            target = np.outer(code[:,1-i],PLUS)
            actual = run(s,r,PLUS)
            error = max(error, np.linalg.norm(actual-target))
            reference_independence = max(reference_independence,
                                         np.linalg.norm(run(s,-r,PLUS)-actual))
            dark = run(s,r,PLUS,apply_flip=False)[:,1]
            dark_error = max(dark_error,np.linalg.norm(dark-code[:,1-i]/math.sqrt(2)))
            assert np.isclose(np.linalg.norm(code[:,i].conj() @ run(s,r,PLUS,-1)),1)
    assert max(error,reference_independence,dark_error)<1e-12
    source_tests = []
    for phi in data['candidate_relative_phases_in_pi']:
        candidate = np.array([1.,np.exp(1j*math.pi*phi)])/math.sqrt(2)
        records = [code[:,1-i].conj() @ run(s,1,candidate) for i,s in enumerate(signs)]
        overlap = np.vdot(records[1],records[0]).real
        assert np.isclose(overlap, math.cos(math.pi*phi))
        source_tests.append(dict(phi_over_pi=phi, charge_order_success=1.,
                                 balanced_parent_echo=(1+overlap)/2))
    direct_tests = []
    # Gamma_r -> site excitation with r -> even two-photon packet.
    # That packet and the other gamma then go to orthogonal neutral direct-pair lines.
    for angle in data['direct_capture_phase_error_in_pi']:
        successes = []
        column_errors = []
        for i,s in enumerate(signs):
            for r in signs:
                g = emitter['emission'](s,r)
                e = np.eye(3)
                transducer = pulse(exchange(e[2],e[1])) @ pulse(r*exchange(e[1],e[0]))
                two = (transducer @ (g[0]*e[0]))[2]
                # The two resonances above contribute (-i)^2; a fixed route phase
                # on the untouched ray makes the two interfering histories comparable.
                written = two*PLUS+(-g[1])*np.exp(1j*math.pi*angle)*(-MINUS)
                result = code @ written
                expected = code @ ((PLUS-s*np.exp(1j*math.pi*angle)*MINUS)/math.sqrt(2))
                column_errors.append(np.linalg.norm(result-expected))
                if angle == 0:
                    assert np.allclose(result,code[:,1-i])
                successes.append(abs(np.vdot(code[:,1-i],result))**2)
        probability = (1+math.cos(math.pi*angle))/2
        assert np.allclose(successes,probability)
        assert max(column_errors)<1e-12
        direct_tests.append(dict(phi_over_pi=angle, charge_order_success=probability,
                                 full_column_error_in_one_common_phase=max(column_errors)))
    # A solo photon obtained with a balanced reference is maximally mixed for either s.
    for s in signs:
        ensemble = [emitter['emission'](s,r) for r in signs]
        rho = sum(np.outer(v,v.conj()) for v in ensemble)/2
        assert np.allclose(rho,EYE/2)
    output = {
        'whole_map_max_column_error':error, 'opposite_reference_difference':reference_independence,
        'uncorrected_dark_success_all_columns':0.5, 'dark_postselection_error':dark_error,
        'isolated_photon_with_balanced_r_best_success':0.5,
        'reversed_second_reference_correct_order':0.,
        'ancilla_return_tests':source_tests, 'incoherent_equal_stock_parent_echo':0.5,
        'direct_spectral_capture_tests':direct_tests
    }
    return output


def rounded(x):
    if isinstance(x, dict):
        return {key:rounded(v) for key,v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(float(x),12) or 0.


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    verify = parser.parse_args().check
    out = rounded(calculate(json.loads((HERE/'inputs.json').read_bytes())))
    wire = (json.dumps(out,indent=2)+'\n').encode()
    path = HERE/'results.json'
    if verify:
        assert path.read_bytes()==wire,'1971 results mismatch'
    else:
        path.write_bytes(wire)
    print('1971 verified',hashlib.sha256(wire).hexdigest()[:12])
