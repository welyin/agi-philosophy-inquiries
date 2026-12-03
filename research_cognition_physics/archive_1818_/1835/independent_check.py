"""Signed singlet insertions as a field coherence test on an arbitrary shape."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = runpy.run_path(str(ROOT/'archive_1234_1280/1237/check.py'))
PULSE = json.loads((ROOT/'archive_1353_1363/1357/battery_results.json').read_bytes())
GEOMETRY = json.loads((HERE/'../1828/results.json').read_bytes())


def close(a,b):
    np.testing.assert_allclose(a,b,atol=7e-12,rtol=0)


def permute(t,order):
    n=len(order)
    return t.reshape((2,)*n+(-1,)).transpose(tuple(order)+(n,)).reshape(2**n,-1)


def path_operators():
    v4,v6=[OLD['singlet_basis'](n) for n in (4,6)]
    pair=np.array([0,1,-1,0])/np.sqrt(2)
    initial=np.kron(v4,pair[:,None])
    u0=v6.conj().T@initial
    u1=v6.conj().T@permute(initial,[4,5,0,1,2,3])
    # Fixed phase reversal is the physical reversal of the two added legs.
    close(permute(v6@u1,[1,0,2,3,4,5]),-v6@u1)
    close(u0.conj().T@u1,v4.conj().T@np.outer(np.kron(pair,pair),np.kron(pair,pair))@v4)
    ports=[]
    for order in [(0,1,2,3),(0,2,1,3),(0,3,2,1)]:
        p4=v4.conj().T@permute(v4,order)
        p6=v6.conj().T@permute(v6,order+(4,5))
        close(p6@u0@p4.conj().T,u0)
        ports.append((u0,p6@u1@p4.conj().T))
    shapes=[a.conj().T@b for a,b in ports]
    close(sum(shapes),1.5*np.eye(2))
    close([[np.trace(a@b) for b in shapes] for a in shapes],.75*np.eye(3)+.25)
    return ports


def six_effect(a,b,sign,theta):
    # Field index first, bound state order (two four-leg, five six-leg).
    h=np.zeros((21,21),complex)
    h[2:7,7:9]=a
    h[2:7,14:16]=sign*b
    h+=h.conj().T.copy()
    total=np.kron(np.diag([0,1,1]),np.eye(7))+np.kron(np.eye(3),np.diag([0,0,1,1,1,1,1]))
    close(h@total,total@h)
    values,vectors=np.linalg.eigh(h)
    u=(vectors*np.exp(-1j*theta*values))@vectors.conj().T
    four=[0,1,7,8,14,15]
    six=[7*m+j for m in range(3) for j in range(2,7)]
    amplitudes=u[np.ix_(six,four)]
    return amplitudes.conj().T@amplitudes


def field_states(stopped):
    row=PULSE[f'pulse_True_store_clock_frozen_{stopped}'][1]
    field=[]
    for out in row['joint_field_store_densities']:
        raw=np.array(out['real'])+1j*np.array(out['imag'])
        # The m=0 store is b=2, while m=1,2 share b=1.
        raw[0,1:]=0
        raw[1:,0]=0
        field.append(raw)
    close(np.trace(sum(field)),1)
    return field


def run():
    ports=path_operators()
    field_number=np.diag([0.,1,1])
    off=np.array([[0,0,0],[0,0,.5],[0,.5,0]])
    theta=np.pi/(2*np.sqrt(2))
    sources={str(s):field_states(s) for s in (False,True)}
    for s,rhos in sources.items():
        rho=sum(rhos)
        close(np.diag(rho),[1/9,4/9,4/9])
        close(np.trace(off@rho),4/9 if s=='False' else 0)
    tables={}
    for angle in [theta,.4,1.5]:
        plusminus=[]
        l1=np.sin(angle)**2
        l2=np.sin(np.sqrt(2)*angle)**2
        for sign in [1,-1]:
            effects=[six_effect(a,b,sign,angle) for a,b in ports]
            effect=sum(effects)/3
            expected=(l1/2+l2/4)*field_number+sign*l2/2*off
            close(effect,np.kron(expected,np.eye(2)))
            plusminus.append(effect)
        close(plusminus[0]-plusminus[1],l2*np.kron(off,np.eye(2)))
        tag_minus=sources['True'][1]/np.trace(sources['True'][1])
        close(tag_minus,np.diag([0,0,1]))
        fixture=np.kron(tag_minus,np.array([[.7,.2],[.2,.3]]))
        a,b=ports[0]
        single=six_effect(np.zeros_like(a),b,1,angle)
        p_one=np.trace(single@fixture).real
        p_two=np.trace(plusminus[0]@fixture).real
        close(4*p_two-2*p_one,l2)
        if angle!=theta:
            continue
        for s, rhos in sources.items():
            incoming=np.array([[.3,.1j],[-.1j,.7]])
            joint=[[float(np.trace(e@np.kron(r,incoming)).real) for r in rhos] for e in plusminus]
            probs=[sum(p) for p in joint]
            area=GEOMETRY['old_total_area']
            tables[s]={'raw_six_probability_two_signs':[round(p,10) for p in probs],
                       'joint_six_and_original_plus_minus':[list(np.round(j,10)) for j in joint],
                       'signed_six_difference':round(probs[0]-probs[1],10),
                       'clock_area_means':[round(area*(1+p/2),8) for p in probs]}
    rounded_difference=(tables['False']['raw_six_probability_two_signs'][0]-
                        tables['True']['raw_six_probability_two_signs'][0])
    assert abs(rounded_difference-2/9)<1.1e-10
    a0,b0=ports[0]
    projector=a0.conj().T@b0
    shape_results={}
    for label,shape in [('common',projector),('orthogonal',np.eye(2)-projector)]:
        eff=six_effect(a0,b0,1,theta)
        shape_results[label]=[round(float(np.trace(eff@np.kron(sum(sources[s]),shape)).real),10)
                              for s in ('False','True')]
    frozen_j=tables['True']['joint_six_and_original_plus_minus'][0]
    assert abs(frozen_j[1]/sum(frozen_j)-.5)<1e-9
    return {'source_keys_store_clock_frozen':tables,
            'original_positive_contact_six_unfrozen_then_frozen':shape_results,
            'trine_effect_identity_angles_checked':3,
            'conditional_probe_minus_probability_when_clock_frozen_and_six':.5,
            'independent_uniform_shape_routes':3,
            'clock_area_positive_contact_history_difference':round(GEOMETRY['old_total_area']/9,8)}


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true')
    args=cli.parse_args()
    result=run()
    path=HERE/'independent_results.json'
    if args.check:
        if json.loads(path.read_bytes())!=result:
            raise SystemExit('1835 independent results differ')
    else:
        with path.open('x',encoding='utf8',newline='\n') as stream:
            stream.write(json.dumps(result,indent=2)+'\n')
    print('1835 independent',hashlib.sha256(path.read_bytes()).hexdigest()[:12])
