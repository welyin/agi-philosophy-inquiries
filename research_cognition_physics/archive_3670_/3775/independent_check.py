"""Independent finite-state reversible realization; --check reads frozen results."""
import argparse
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)
X = np.array([[0,1],[1,0]], dtype=complex)
Z = np.diag([1.,-1.])


def turn(axis, angle):
    return math.cos(angle)*I-1j*math.sin(angle)*axis


def apparatus(U, V, quad_target=None, hidden_edge="alternate_U3"):
    """Each forward arrow has a specified two-rail unitary; inverse is global adjoint."""
    blocks = {name:np.zeros((16,16),dtype=complex) for name in 'UV'}
    for m in range(8):
        step = 1 if m%2 == 0 else -1
        for name, n, action in [('U',(m+step)%8,U), ('V',(m-step)%8,V)]:
            if name == 'U' and m == 3 and hidden_edge == 'alternate_U3' and quad_target is not None:
                action = V @ U @ quad_target.conj().T @ V.conj().T
            elif name == 'V' and m == 6 and hidden_edge == 'main_V6' and quad_target is not None:
                action = U.conj().T @ quad_target @ V @ U
            elif name == 'U' and m == 5 and hidden_edge == 'main_U5' and quad_target is not None:
                action = quad_target @ V @ U @ V.conj().T
            blocks[name][2*n:2*n+2,2*m:2*m+2] = action
    blocks.update({n.lower():a.conj().T for n,a in list(blocks.items())})
    for a in blocks.values():
        assert np.max(np.abs(a.conj().T@a-np.eye(16))) < 1e-12
    return blocks


def propagate(gates, word):
    # Isometry of the full input qubit with arbitrary spectator reference.
    iso = np.eye(16,dtype=complex)[:,:2]
    for c in word:
        iso = gates[c]@iso
    return iso


def read(iso):
    local = iso.reshape((8,2,2))
    p = sum(abs(np.trace(k)/2)**2 for k in local)
    addresses = [i for i,k in enumerate(local) if np.linalg.norm(k)>1e-10]
    assert len(addresses)==1
    return float(p),addresses[0]


def triple(iso, label):
    # P,A,B in that tensor order, GHZ amplitudes 000 and 111.
    gy = np.array([[0,-1j],[1j,0]])
    pauli = {'X':X, 'Y':gy, 'Z':Z}
    witness = np.kron(np.kron(pauli[label[0]],pauli[label[1]]),pauli[label[2]])
    ghz = np.zeros(8,dtype=complex)
    ghz[0]=ghz[7]=1/math.sqrt(2)
    val=0.
    for k in iso.reshape((8,2,2)):
        psi=np.kron(np.eye(4),k)@ghz
        val+=float(np.real(np.vdot(psi,witness@psi)))
    return val


def compute(d):
    u,v=turn(X,d['U_angle_radians']),turn(Z,d['V_angle_radians'])
    g=apparatus(u,v)
    names=['U','V','UV','Uv']
    q=[read(propagate(g,n))[0] for n in names]
    a,b,c,e=q
    calculated=(2*(a+b)+c+e-4*a*b-1)**2
    raw=read(propagate(g,d['word']))
    short=[''.join(w) for n in range(3) for w in product('UVuv',repeat=n)]
    cases=[]
    for prob in d['target_return_probabilities']:
        target=turn(Z,math.acos(math.sqrt(prob)))
        alt=apparatus(u,v,target)
        difference=max(float(np.max(np.abs(propagate(alt,w)-propagate(g,w)))) for w in short)
        p,m=read(propagate(alt,d['word']))
        p3,m3=read(propagate(alt,d['probe_word']))
        assert difference < 1e-12 and abs(p-prob)<1e-12
        cases.append({'requested_probability':prob,'actual_probability':p,'final_address':m,
                      'max_isometry_error_over_all_short_words':difference,'probe_probability':p3,
                       'probe_address':m3,'three_step_XXY':triple(propagate(alt,d['probe_word']),'XXY')})
    main=d['main_word']
    prefix=d['main_probe_word']
    primary={}
    for edge in ['main_V6','main_U5']:
        outcomes=[]
        for prob in d['target_return_probabilities']:
            target=turn(X,math.acos(math.sqrt(prob)))
            alt=apparatus(u,v,target,edge)
            difference=max(float(np.max(np.abs(propagate(alt,w)-propagate(g,w)))) for w in short)
            p,m=read(propagate(alt,main))
            prep=propagate(alt,prefix)
            p3,m3=read(prep)
            yxz=triple(prep,'YXZ')
            assert difference < 1e-12 and abs(p-prob)<1e-12 and m==4 and m3==5
            if edge=='main_V6':
                assert abs(yxz-(2*prob-1))<1e-12
            else:
                assert abs(yxz)<1e-12
            outcomes.append({'requested_probability':prob,'actual_probability':p,
                             'final_address':m,'three_step_address':m3,'three_step_YXZ':yxz,
                             'three_step_GHZ_return':p3,'max_short_isometry_error':difference})
        primary[edge]=outcomes
    ztest=[]
    for prob in (1,0):
        target=turn(Z,math.acos(math.sqrt(prob)))
        alt=apparatus(u,v,target,'main_V6')
        xxx=triple(propagate(alt,prefix),'XXX')
        p4=read(propagate(alt,main))[0]
        assert abs(xxx-(2*prob-1))<1e-12 and abs(p4-prob)<1e-12
        ztest.append({'requested_probability':prob,'four_step_GHZ_return':p4,'three_step_XXX':xxx})
    primary['V6_Z_targets_independent_XXX']=ztest
    primary['ordinary_three_step_XXX']=triple(propagate(g,prefix),'XXX')
    primary['ordinary_quad_probability']=read(propagate(g,main))[0]
    primary['ordinary_three_step_YXZ']=triple(propagate(g,prefix),'YXZ')
    primary['addresses']=[read(propagate(g,main[:k]))[1] for k in range(5)]
    assert primary['addresses']==[0,7,6,5,4]
    delta=d['preparation_error_maximum']
    energy=d['boltzmann_J_K']*d['temperature_K']*math.log(7*(1-delta)/delta)
    return {'main_original_rightmost_first':primary, 'short_word_count':len(short),'calibration_probabilities_U_V_UV_Uv':q,
            'ideal_trace_identity_prediction':calculated,'ordinary_quad_probability':raw[0],
            'ordinary_final_address':raw[1],'ordinary_probe_probability':read(propagate(g,d['probe_word']))[0],
            'ordinary_three_step_XXY':triple(propagate(g,d['probe_word']),'XXY'), 'alternatives':cases,'thermal_preparation_gap_J_if_seven_equal_excited_states':energy,
            'thermal_preparation_gap_GHz_if_seven_equal_excited_states':energy/d['planck_J_s']/1e9,
            'ideal_0_or_1_holdout_separation_at_least':1-2*delta}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else: assert math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-12),(a,b)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    opt=parser.parse_args()
    result=compute(json.loads((HERE/'independent_inputs.json').read_text(encoding='utf8')))
    if opt.check:
        compare(result,json.loads((HERE/'independent_results.json').read_text(encoding='utf8')))
        print('3775 independent check passed')
    else: print(json.dumps(result,indent=2))