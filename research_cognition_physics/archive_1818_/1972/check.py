"""Physical two-quantum capture and feed-forward on the original material register."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
Z = np.diag([1.,-1.])
X = np.eye(2)[::-1]
PLUS = np.array([1.,1.])/math.sqrt(2)
MINUS = np.array([1.,-1.])/math.sqrt(2)


def from_old_chain(cfg):
    old = runpy.run_path(str(HERE/cfg['material_chain']))
    em = runpy.run_path(str(HERE/cfg['emitter']))
    router = runpy.run_path(str(HERE/cfg['physical_router']))
    code, flip = old['physical_pair'](router)
    analyse = old['analyse'](em['pulse'])
    bs = np.array([[.5, 1/math.sqrt(2), .5],
                   [1/math.sqrt(2), 0, -1/math.sqrt(2)],
                   [.5,-1/math.sqrt(2),.5]])
    assert np.allclose(bs.T@bs,np.eye(3))
    # Both entries have exactly two photons. The empty |1,1> input rail is explicit.
    outputs = {}
    for r in (1,-1):
        arms = np.zeros((2,2,4),dtype=complex)  # parent s, neutral output slot, input (s,q)
        for i,s in enumerate((1,-1)):
            gamma = em['emission'](s,r)
            for j,q in enumerate((1,-1)):
                e = np.eye(4)
                h = r*old['exchange'](e[2],e[0])+q*old['exchange'](e[3],e[1])
                excitation = em['pulse'](h) @ np.r_[gamma,[0,0]]
                flags = analyse @ np.r_[excitation[2:],[0,0]]
                physical = np.column_stack((flags[2]*flip@code[:,j],flags[3]*code[:,j]))
                wanted = code[:,1-i]
                assert np.allclose(physical,np.outer(wanted,wanted.conj()@physical))
                arms[i,:,2*i+j] = wanted.conj()@physical
        outputs[r] = np.einsum('fb,sbi->fsi',bs[:,[0,2]],arms)
    assert np.allclose(outputs[1],outputs[-1])
    operators = outputs[1]
    plus_map = np.kron(np.eye(2),PLUS[None,:])
    minus_map = Z @ np.kron(np.eye(2),MINUS[None,:])
    assert np.allclose(operators, [plus_map/math.sqrt(2),minus_map,plus_map/math.sqrt(2)])
    assert np.allclose(sum(k.conj().T@k for k in operators),np.eye(4))
    return operators


def random_joint_state():
    rng = np.random.default_rng(1972)
    wave = rng.normal(size=12)+1j*rng.normal(size=12)
    wave /= np.linalg.norm(wave)
    return np.outer(wave,wave.conj()).reshape(2,2,3,2,2,3)


def test_feedback(ops,visibility,bit_error):
    original = random_joint_state()
    reduced = np.trace(original,axis1=1,axis2=4).reshape(6,6)
    original = original.reshape(12,12)
    actual = np.zeros_like(reduced)
    for true_index,k in enumerate(ops):
        # An independent physical phase flip in the outgoing two-ray system before
        # the analyser swaps the ideal X-result. Combine with relay error after it.
        failure = (1-visibility*(1-2*bit_error))/2
        for wrong,weight in ((False,1-failure),(True,failure)):
            correct = (true_index==1) != wrong
            operation = np.kron((Z if correct else np.eye(2))@k,np.eye(3))
            actual += weight*operation@original@operation.conj().T
    logical_z = np.kron(Z,np.eye(3))
    expected = (1-failure)*reduced+failure*logical_z@reduced@logical_z
    assert np.allclose(actual,expected)
    return np.linalg.norm(actual-expected)


def calculate(cfg):
    ops = from_old_chain(cfg)
    mum = cfg['receiver_initial_rest_energy_in_epsilon']
    motion = []
    for n in range(3):
        rest = math.sqrt(mum*mum+2*mum*n)
        kinetic = mum+n-rest
        assert math.isclose(rest+kinetic,mum+n)
        assert math.isclose((mum+n)**2-n*n,rest**2)
        motion.append(dict(n=n,final_rest_energy=rest,energy_gain=n,forward_impulse=n,kinetic=kinetic))
    kc = motion[2]['kinetic']-2*motion[1]['kinetic']
    examples = {}
    for name,sigma in (('even',np.outer(PLUS,PLUS)),('odd',np.outer(MINUS,MINUS)),
                       ('unoriented_mixture',np.eye(2)/2),('definite_plus',np.diag([1.,0.]))):
        state = np.kron(np.diag([.25,.75]),sigma)
        probabilities = [np.trace(k@state@k.conj().T).real for k in ops]
        per_end = 2*probabilities[0]+probabilities[1]
        assert np.isclose(per_end,1.)
        assert np.isclose(probabilities[1],(1-np.trace(X@sigma))/2)
        examples[name] = {'probabilities_A2_A1_A0':probabilities,
                          'mean_energy_gain_at_A':per_end, 'dimensionless_impulse_product':probabilities[1],
                          'sum_receiver_kinetic':(1-probabilities[1])*motion[2]['kinetic']
                                                +2*probabilities[1]*motion[1]['kinetic']}
    v,err = cfg['matched_real_pair_visibility'],cfg['feedback_bit_error_rate']
    eta = cfg['separate_local_efficiency_test']
    local_wrong = [eta*(1-eta),1-eta]
    assert np.allclose(local_wrong,[.5*math.comb(2,1)*eta*(1-eta),1-eta])
    return {'receiver_ladder_in_epsilon_and_epsilon_over_c':motion,
            'even_minus_odd_total_kinetic':kc,
            'independent_deposit_tests':examples,
            'joint_state_verification_ideal_error':test_feedback(ops,1,0),
            'joint_state_verification_noisy_error':test_feedback(ops,v,err),
            'calibrated_visibility_and_feedback_half_diamond_error':(1-v*(1-2*err))/2,
            'imperfect_local_counter_only_wrong_feedback_even_odd':local_wrong,
            'separate_local_counter_only_worst_half_diamond_error':max(local_wrong)}


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean(v) for v in value]
    return round(float(value),12) or 0.


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    verify = p.parse_args().check
    output = clean(calculate(json.loads((HERE/'inputs.json').read_bytes())))
    wire = (json.dumps(output,indent=2)+'\n').encode()
    target = HERE/'results.json'
    if verify:
        assert target.read_bytes()==wire,'1972 result mismatch'
    else:
        target.write_bytes(wire)
    print('1972 verified',hashlib.sha256(wire).hexdigest()[:12])
