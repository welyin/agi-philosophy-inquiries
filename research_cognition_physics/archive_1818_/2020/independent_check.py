"""Test joint return from a coherent bank of equal-gap old records before a two-packet reader."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def number(value):
    return round(float(value), 12) + 0.0


def check_close(observed, expected):
    np.testing.assert_allclose(observed, expected, atol=2e-12, rtol=0)


def collector(count):
    """First live port of each subtree continues to the next paid contact."""
    assert count > 1 and count.bit_count() == 1
    # Set the two empty cells' common free phase to one. This is the true
    # partial exchange restricted to the single-excitation sector plus vacuum.
    local = np.exp(1j*np.pi/4) * np.array([[1, -1j], [-1j, 1]])/np.sqrt(2)
    circuit = np.eye(count, dtype=complex)
    stride = 1
    gates = 0
    while stride < count:
        for first in range(0, count, 2*stride):
            pair = [first, first+stride]
            circuit[pair, :] = local @ circuit[pair, :]
            gates += 1
        stride *= 2
    check_close(circuit.conj().T @ circuit, np.eye(count))
    assert gates == count-1
    return circuit, gates


def cut_test(circuit, removed):
    bright = circuit[0,:].conj()
    kept = bright.copy()
    kept[:removed] = 0.
    difference = np.outer(bright,bright.conj()) - np.outer(kept,kept.conj())
    eigenvalues, eigenstates = np.linalg.eigh(difference)
    a = removed/len(bright)
    bound = (a+np.sqrt(4*a-3*a*a))/2
    check_close(max(abs(eigenvalues)), bound)
    probe = eigenstates[:,-1]
    achieved = abs(circuit[0]@probe)**2 - abs(np.vdot(kept,probe))**2
    check_close(achieved, bound)
    return dict(removed=removed, discarded_mode_weight=number(a),
                worst_full_vs_cut=number(bound), worst_block_dephased=number(a),
                worst_every_address_classical=number(1/len(bright)))


def material():
    old = runpy.run_path(str(HERE.parent/'2017'/'check.py'))
    old['verify_cells']()
    q, source, _, _ = old['sources']()
    check_close(source, source[0,0]*np.eye(9))
    check_close(q, 3/8)
    swap_named = np.eye(3)[:,[1,0,2]]
    swap_both = np.kron(swap_named,swap_named)
    rows = {}
    for name,p in old['P'].items():
        check_close(p@swap_both,swap_both@p)
        rows[name] = [q**4*(abs(np.trace(u@p))/9)**2 for u in [np.eye(9),swap_both]]
    assert [[Fraction(v).limit_denominator() for v in rows[s]] for s in ('plus','minus')] == [
        [Fraction(9,1024),Fraction(1,1024)],[Fraction(9,4096),Fraction(1,4096)]]
    return rows


def calculate():
    returns = material()
    cases = {}
    for count in (2,4,8,16,64):
        circuit, gates = collector(count)
        bright = circuit.conj().T[:,0]
        dark = bright.copy()
        dark[:count//2] *= -1
        check_close(abs(bright)**2,np.full(count,1/count))
        check_close(abs(dark)**2,abs(bright)**2)
        check_close(circuit@bright,np.eye(count)[:,0])
        check_close(circuit[0]@dark,0.)
        scenarios = {}
        for name, pr in (('bright',abs(circuit[0]@bright)**2),('recorded_address',1/count),
                         ('dark',abs(circuit[0]@dark)**2)):
            scenarios[name] = dict(at_receiver=number(pr),
                per_two_ready_business_roots={s:number((1-pr)*base+pr*turned) for s,(base,turned) in returns.items()})
        cases[str(count)] = dict(forward_local_contacts=gates, layers=count.bit_length()-1,
            matched_histories=scenarios, single_address_cut=cut_test(circuit,1),
            half_bank_cut=cut_test(circuit,count//2))
    return dict(complete_original_material_return_rates={k:list(map(number,v)) for k,v in returns.items()},
                charged_work_unchanged=({'plus':[2,0], 'minus':[0,2]}), coherent_banks=cases)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=(json.dumps(calculate(),indent=2)+'\n').encode()
    dest=HERE/'independent_results.json'
    if args.check:
        if dest.read_bytes()!=result:
            raise ValueError('Coherent return or receiver audit changed')
    else:
        dest.write_bytes(result)
    print('2020 independent',hashlib.sha256(result).hexdigest()[:12])
