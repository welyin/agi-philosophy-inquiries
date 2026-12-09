"""A thermally prepared internal pair feeds two locally unpolarized ring references."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)
PAULI = (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))
SINGLET = (np.eye(4)-sum(np.kron(p, p) for p in PAULI))/4


def embed(pauli, index, dims):
    out = np.array([[1.]])
    for j, dim in enumerate(dims):
        out = np.kron(out, pauli if j==index else np.eye(dim))
    return out


def pair_singlet(a, b):
    dims=(2, 2, 2)
    return (np.eye(8)-sum(embed(p, a, dims) @ embed(p, b, dims) for p in PAULI))/4


def written_state(p0, contacts):
    # Ordered local source A,W and recipient B, before the test signal arrives.
    saw = pair_singlet(0, 1)
    sab = pair_singlet(0, 2)
    swb = pair_singlet(1, 2)
    rho0 = (p0*saw+(1-p0)*(np.eye(8)-saw)/3)/2
    gate = swb + (1j)**contacts * (np.eye(8)-swb)
    rho = gate @ rho0 @ gate.conj().T
    ab = np.trace(rho.reshape((2,)*6), axis1=1, axis2=4).reshape((4,4))
    np.testing.assert_allclose(np.trace(ab.reshape(2,2,2,2),axis1=0,axis2=2), I/2, atol=1e-12)
    np.testing.assert_allclose(np.trace(ab.reshape(2,2,2,2),axis1=1,axis2=3), I/2, atol=1e-12)
    q = np.trace(rho @ sab).real
    qaw = np.trace(rho @ saw).real
    np.testing.assert_allclose(q+qaw, p0+.25)
    np.testing.assert_allclose(q, .25 + np.sin(contacts*np.pi/4)**2*(p0-.25))
    np.testing.assert_allclose(ab, q*SINGLET+(1-q)*(np.eye(4)-SINGLET)/3, atol=1e-12)
    return float(q), float(qaw)


def seam(index):
    # Signal order 1,3 (doublet), then 2 (spectator), followed by A and B.
    ps = pair_singlet(0, index)
    w = np.zeros((12,12), complex)
    w[:8,:8] = ps + 1j*(np.eye(8)-ps)
    w[8:,8:] = -1j*np.eye(4)
    return w


def graph_readouts(bonds, times):
    size=12
    h=np.zeros((5*size,5*size), complex)
    for (a,b), w in zip(bonds, (np.eye(size),np.eye(size),seam(1),np.eye(size),np.eye(size),seam(2))):
        sa, sb = slice(size*a,size*(a+1)), slice(size*b,size*(b+1))
        h[sb,sa], h[sa,sb] = -w,-w.conj().T
    e, v = np.linalg.eigh(h)
    vr=v[:size,:]
    out={}
    for tau in times:
        block=(vr*np.exp(-1j*tau*e)) @ vr.conj().T
        effects = {'ramsey_real':(block+block.conj().T)/2,
                   'ramsey_imag':(block-block.conj().T)/(2j),'return_probability':block.conj().T @ block}
        table={}
        for key, effect in effects.items():
            ab = np.trace(effect.reshape(3,4,3,4),axis1=0,axis2=2)/3
            singlet = float(np.trace(ab @ SINGLET).real)
            triplet = float(np.trace(ab @ (np.eye(4)-SINGLET)).real/3)
            np.testing.assert_allclose(ab,singlet*SINGLET+triplet*(np.eye(4)-SINGLET), atol=1e-12)
            table[key] = [triplet, singlet]
        out[str(tau)] = table
    m = (vr*(e**6)) @ vr.conj().T
    op=np.trace(m.reshape(3,4,3,4),axis1=0,axis2=2)/3
    np.testing.assert_allclose(op,102*np.eye(4)-(4/3)*SINGLET,atol=1e-10)
    return out


def calculate(cfg):
    graph=json.loads((HERE/cfg['physical_graph']).read_bytes())
    out=graph_readouts(graph['bonds'],cfg['times'])
    bench={}
    for boltz in cfg['boltzmann_factors_exp_betaJ']:
        p0=boltz/(3+boltz)
        for n in cfg['contacts']:
            q, qaw = written_state(p0,n)
            obs={k:(1-q)*a+q*b for k,(a,b) in out['3'].items()}
            bench[f'{boltz},{n}']={'q_AB':q,'q_AW':qaw,'source_AW_energy_increase_in_J':p0-qaw,
                                  'AB_test_bond_energy_change_in_J':.25-q,'late_readout_T3':obs,
                                  'root_moment_six':102-4*q/3}
    c=cfg['contract']
    half_stat=c['sampling_halfwidth']
    count=math.ceil(2*math.log(2*c['simultaneous_observables']/c['failure_probability'])/half_stat**2)
    budgets={}
    for key,(a,b) in out['3'].items():
        # One-contact read. sin-squared derivative wrt the partial-swap angle <= 1.
        delta_q=.5*c['source_singlet_probability_halfwidth']+c['exchange_pulse_angle_halfwidth']
        norm=3*c['loaded_hamiltonian_norm_error_in_t']+(4+c['loaded_hamiltonian_norm_error_in_t'])*c['clock_error_in_hbar_over_t']
        e=(abs(b-a)*delta_q+2*c['per_preparation_trace_distance_other']+
           (2 if key=='return_probability' else 1)*norm+c['other_readout_systematic_halfwidth']+half_stat)
        sep = (a+(b-a)*.5)
        budgets[key]={'nominal_margin_above_nearest_separable_endpoint_15':abs(b-a)*(bench['15,1']['q_AB']-.5),
                      'separable_boundary_q_half':sep,'halfwidth':e}
    assert any(v['nominal_margin_above_nearest_separable_endpoint_15']>2*v['halfwidth'] for v in budgets.values())
    return {'graph_calibration_triplet_singlet':out,'experiments':bench,'half_contact_error_budget':budgets,
            'shots_per_bounded_readout':count}


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            check(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=2e-10,atol=3e-11)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    g=cli.add_mutually_exclusive_group(required=True)
    g.add_argument('--write',action='store_true')
    g.add_argument('--check',action='store_true')
    args=cli.parse_args()
    result=calculate(json.loads((HERE/'inputs.json').read_text(encoding='utf8')))
    p=HERE/'results.json'
    if args.write:
        with p.open('x',encoding='utf8') as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write('\n')
    else:
        check(result,json.loads(p.read_bytes()))
        print('3001: shared invariant exchange, thermal source, bond work, witness and clock checked')
