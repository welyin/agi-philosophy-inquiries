"""Exact multi-transfer amplitudes and finite-ladder coherence capacity."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def process(cfg):
    max_n = cfg['reservoir_maximum_number']
    n = max_n+1
    w = cfg['reservoir_step']
    e = np.array([*cfg['assisted_gaps_A_M_B'],cfg['reference_energy']])
    bare = np.diag((e[:,None]+np.arange(n)*w).reshape(-1))
    coupling = np.zeros_like(bare)
    for m in range(n):
        coupling[m,n+m] = coupling[n+m,m] = cfg['g_A']
        if m<max_n:
            coupling[n+m,2*n+m+1] = coupling[2*n+m+1,n+m] = cfg['g_B']
    np.testing.assert_allclose(coupling@bare,bare@coupling)
    energies, basis=np.linalg.eigh(coupling)
    T = np.pi/np.hypot(cfg['g_A'],cfg['g_B'])
    u=(basis*np.exp(-1j*energies*T))@basis.T
    transfer=u[2*n:3*n,:n]
    bypass=u[3*n:,3*n:]
    rows={}
    for sign in (1,-1):
        psi=(np.eye(n)[1]+sign*np.eye(n)[3])/np.sqrt(2)
        active=psi.copy()
        idle=psi.copy()
        history=[]
        for k in (1,2):
            # Old outputs remain in the physical storage arms. Compensate the known minus sign.
            active=-transfer@active
            idle=bypass@idle
            F=np.linalg.norm(active+idle)**2/4
            history.append({'transmission':float(np.linalg.norm(active)**2),'joint_partner_fidelity':float(F),
                            'battery_gain_if_transmitted':float(np.arange(n) @ (abs(active)**2-abs(psi)**2)*w)})
            np.testing.assert_allclose(F, .5 if k==1 else .5+sign*.25, atol=1e-12)
        rows[str(sign)]=history
    limits={}
    for k in (1,2):
        d=max_n-k
        shift=np.diag(np.ones(d-k),-k) if d>k else np.zeros((d,d))
        best=np.linalg.eigvalsh((shift+shift.T)/2)[-1]
        formula=np.cos(np.pi/(int(np.ceil(d/k))+1))
        np.testing.assert_allclose(best,formula,atol=1e-12)
        K=k+1
        while (1+np.cos(np.pi/(int(np.ceil((K-k)/k))+1)))/2 < .99:
            K+=1
        limits[str(k)]={'best_partner_fidelity':float((1+best)/2),'first_K_for_99_percent':K}
    return {'two_input_families':rows,'safe_ladder_capacity':limits}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-12)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--write',action='store_true')
    args=cli.parse_args()
    out=process(json.loads((HERE/'inputs.json').read_bytes()))
    path=HERE/'independent_results.json'
    if args.write:
        with path.open('x',encoding='utf8') as f:
            json.dump(out,f,indent=2,allow_nan=False)
            f.write('\n')
    else:
        compare(out,json.loads(path.read_bytes()))
        print('3005: repeated bare clock conversion, old partner and finite battery capacity verified')
