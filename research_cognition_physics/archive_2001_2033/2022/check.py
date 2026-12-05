"""Bound a finite adaptive sequence from local-in-time return checks, without a memory eigenvalue."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def rounded(x):
    return 0.0 if abs(x)<1e-14 else float(f'{float(x):.12g}')


def check_close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=3e-12)


def physical_channels(projs, phase):
    dim = projs['plus'].shape[0]
    rare = np.diag([0.,1.])
    h = np.array([[1.,1.],[1.,-1.]])/np.sqrt(2.)
    z = np.diag([1.,-1.])
    address = np.zeros((dim,dim),complex)
    address[0,0] = 1.
    angle = np.expm1(1j*phase)
    plus = np.kron(projs['plus'],h) + angle*np.kron(address,h@rare)
    rows = {'plus':plus,'minus':np.kron(projs['minus'],z)}
    check_close(sum(k.conj().T@k for k in rows.values()),np.eye(2*dim))
    return rows


def calibration(rows, projs, memory, q):
    dim = projs['plus'].shape[0]
    m = len(memory)
    training = np.kron(np.eye(dim)/dim,memory)
    joint_end = np.zeros_like(training,dtype=complex)
    loss = 0.
    overlaps = 0.
    returns = {}
    for name,k in rows.items():
        p = projs[name]
        rank = round(np.trace(p).real)
        coeff = np.einsum('ab,ambn->mn',p.conj(),k.reshape(dim,m,dim,m))/rank
        residual = k-np.kron(p,coeff)
        loss += np.trace(residual@training@residual.conj().T).real
        overlaps += rank/dim*np.trace(coeff@memory@coeff.conj().T).real
        part = k@training@k.conj().T
        joint_end += part
        raw = np.einsum('aman->mn',k.reshape(dim,m,dim,m))/dim
        a = np.trace(raw@memory@raw.conj().T).real
        # Here the two physical effects are exact. Hence the original return
        # and the ideal full-sector overlap obey f_s=a_s/p_s without using M.
        check_close(a/(rank/dim),rank/dim*np.trace(coeff@memory@coeff.conj().T).real)
        returns[name] = rounded(q**4*a)
    check_close(loss,1-overlaps)
    new_memory = np.trace(joint_end.reshape(dim,m,dim,m),axis1=0,axis2=2)
    return loss,returns,new_memory,training


def update_branches(branches, rows, feedback, dim, mem):
    result = {}
    for history,psi in branches.items():
        for name,k in rows.items():
            out = (k@psi.reshape(dim*mem,dim)).reshape(dim,mem,dim)
            if name == 'plus':
                out = np.einsum('ab,bmr->amr',feedback,out)
            result[history+(name,)] = out
    return result


def output_difference(branches, targets, dim):
    distance = 0.
    total = 0.
    for history,psi in branches.items():
        a = psi.transpose(0,2,1).reshape(dim*dim,-1)
        ideal = targets[history].transpose(0,2,1).reshape(dim*dim,-1)
        diff = a@a.conj().T - ideal@ideal.conj().T
        distance += np.sum(abs(np.linalg.eigvalsh(diff)))/2
        total += np.vdot(psi,psi).real
    check_close(total,1.)
    return distance


def calculate():
    cfg = json.loads((HERE/'inputs.json').read_bytes())
    old = runpy.run_path(str(HERE/cfg['original_instrument']))
    q,source,_,_ = old['sources']()
    check_close(q,3/8)
    check_close(source,source[0,0]*np.eye(9))
    old['verify_cells']()
    for s in old['P']:
        assert list(old['meter'](s,True))==cfg['work_readings'][s]
    dim = cfg['business_dimension']
    projs = old['P']
    rows = physical_channels(projs,cfg['intraword_phase_radians'])
    ideal = {s:np.kron(p,np.eye(1)) for s,p in projs.items()}
    memory_seed = np.array(cfg['hidden_initial_state'],complex)
    memory = np.outer(memory_seed,memory_seed.conj())
    bell = np.eye(dim)/np.sqrt(dim)
    branches = {():np.einsum('ar,m->amr',bell,memory_seed)}
    targets = {():bell[:,None,:].astype(complex)}
    feedback = np.kron(np.eye(3)[:,cfg['data_pulse_after_plus']],np.eye(3))
    cumulative = 0.
    stats = []
    for slot in range(1,cfg['declared_horizon']+1):
        loss,returns,memory,training = calibration(rows,projs,memory,q)
        if slot == 1:
            fixture = json.loads((HERE/cfg['registered_one_step_returns']).read_bytes())
            check_close(returns['plus'],9/1024)
            assert fixture['hidden_flip']['first_pure']['plus']['signed_correct_work_and_both_returns_per_two_roots']=='9/1024'
        # Verify the operator comparison on a true coherent-feedback tester. It
        # keeps the original partner and all flags and returns the quantum output.
        actual = sum(v.reshape(2*dim,dim)@v.reshape(2*dim,dim).conj().T for v in branches.values())
        weight = dim**(2*slot-1)
        assert np.min(np.linalg.eigvalsh(weight*training-actual)) >= -1.e-10
        cumulative += np.sqrt(2*weight*loss)
        branches = update_branches(branches,rows,feedback,dim,2)
        targets = update_branches(targets,ideal,feedback,dim,1)
        distance = output_difference(branches,targets,dim)
        assert distance <= cumulative+3.e-12
        stats.append(dict(slot=slot,loss=rounded(loss),raw_terminal_returns_per_two_ready_roots=returns,
                          all_prefix_sources_and_return_prefactor=rounded(q**(2*slot+2)),
                          visible_adaptive_distance=rounded(distance),all_testers_upper=rounded(min(1.,cumulative)),
                          smallest_memory_eigenweight_after_probe=rounded(np.linalg.eigvalsh(memory)[0])))
    return dict(slots=stats,initial_memory_minimum_eigenweight=0,
                unit_of_error='unconditional half trace distance including all public sign and measured work labels')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    data=(json.dumps(calculate(),indent=2)+'\n').encode()
    file=HERE/'results.json'
    if args.check:
        if file.read_bytes()!=data:
            raise ValueError('Bound or adaptive return differs from the saved result')
    else:
        file.write_bytes(data)
    print('2022',hashlib.sha256(data).hexdigest()[:12])
