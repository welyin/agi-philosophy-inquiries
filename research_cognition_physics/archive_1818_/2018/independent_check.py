"""Lift a faithful-memory return test to reusable instruments and test the rare-state cost."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
D = 9
M = 2
SWAP = np.eye(D).reshape(3, 3, D).transpose(1, 0, 2).reshape(D, D)
PROJECTORS = [(np.eye(D)+SWAP)/2, (np.eye(D)-SWAP)/2]
RANKS = [6, 3]
FLIP = np.array([[0., 1.], [1., 0.]])


def scalar(x):
    return float(f'{float(x):.12g}') + 0.0


def opnorm(v):
    return float(np.linalg.norm(v, 2))


def instrument(angle, slip):
    # Each output row denotes a public sign and a resolved work result. The third row
    # is the plus sign with the wrong work receipt; its energy compensation is explicit.
    address = np.zeros((D,D))
    address[0,0] = 1.
    kicked = PROJECTORS[0] + np.expm1(1j*angle)*address
    ctrl0 = FLIP @ np.diag([1.,0.])
    ctrl1 = FLIP @ np.diag([0.,1.])
    return [np.kron(PROJECTORS[0],ctrl0) + np.sqrt(1-slip)*np.kron(kicked,ctrl1),
            np.kron(PROJECTORS[1],FLIP), np.sqrt(slip)*np.kron(kicked,ctrl1)]


def audit(rows, weights):
    norm_weight = np.kron(np.eye(D)/np.sqrt(D), np.diag(np.sqrt(weights)))
    q = 3/8
    probabilities, rooted, leakages, fidelities = [],[],[],[]
    lifted, polar = [],[]
    for z,k in enumerate(rows):
        chips = k.reshape(D,M,D,M)
        prob = np.linalg.norm(k @ norm_weight,'fro')**2
        probabilities.append(scalar(prob))
        if z >= len(PROJECTORS):
            lifted.append(np.zeros_like(k))
            polar.append(np.zeros_like(k))
            continue
        p = PROJECTORS[z]
        rank = RANKS[z]
        # Coefficients of the orthogonal Hilbert-Schmidt projection onto span(P_s).
        b = np.einsum('ab,ambn->mn',p.conj(),chips)/rank
        projected = np.kron(p,b)
        lifted.append(projected)
        u,_,vh = np.linalg.svd(b)
        polar.append(np.kron(p,u@vh))
        partner_amplitude = np.einsum('aman->mn',chips)
        frac = np.asarray(weights)[None,:]
        a = np.sum(abs(partner_amplitude/D)**2*frac)
        wrong_domain = k @ np.kron(np.eye(D)-p,np.eye(M))
        leakage = np.linalg.norm(wrong_domain @ norm_weight,'fro')**2
        true_f = rank/D * np.sum(abs(b)**2*frac)
        certified = max(0.,np.sqrt(a)-np.sqrt((1-rank/D)*leakage))**2/(rank/D)
        assert certified <= true_f+1.e-12
        rooted.append(scalar(q**4*a))
        leakages.append(scalar(leakage))
        fidelities.append(true_f)
    v, v0, vpolar = map(np.vstack,(rows,lifted,polar))
    np.testing.assert_allclose(v.conj().T@v,np.eye(D*M),rtol=0,atol=2.e-12)
    np.testing.assert_allclose(vpolar.conj().T@vpolar,np.eye(D*M),rtol=0,atol=2.e-12)
    loss = float(1.-sum(fidelities))
    weighted = float(np.linalg.norm((v-v0) @ norm_weight,'fro')**2)
    assert abs(loss-weighted) < 2.e-12
    delta = np.sqrt(D*weighted/min(weights))
    assert opnorm(v-v0) <= delta+2.e-10
    assert opnorm(v-vpolar) <= 2*delta+2.e-10
    residual = v-v0
    remainder = residual.conj().T@residual
    for p, rank in zip(PROJECTORS,RANKS):
        restrict = np.kron(p,np.eye(M))
        gram = (restrict @ remainder @ restrict).reshape(D,M,D,M)
        average = np.einsum('aman->mn',gram)/rank
        reference = (restrict @ (np.eye(D*M)-v0.conj().T@v0) @ restrict).reshape(D,M,D,M)
        np.testing.assert_allclose(average,np.einsum('aman->mn',reference)/rank,rtol=0,atol=1.e-12)
        assert opnorm(average) <= delta**2/rank+1.e-12
    if delta < 1.:
        b = delta**2/min(RANKS)
        sharpened = min(1.,delta+b/(1+np.sqrt(1-b)))
    else:
        sharpened = 1.
    return dict(loss=scalar(weighted), root_pair_returns=rooted, wrong_input_leakage=leakages,
                output_probabilities=probabilities, lift_operator_error=scalar(opnorm(v-vpolar)),
                half_diamond_upper=scalar(min(1.,2*delta)), sharper_half_diamond_upper=scalar(sharpened))


def calculate():
    old = json.loads((HERE.parent/'2015/independent_results.json').read_bytes())
    old_returns=[old['instruments']['luders'][s]['whole_ready_two_tree_return_click'] for s in ('plus','minus')]
    exact = audit(instrument(0.,0.),[.8,.2])
    np.testing.assert_allclose(exact['root_pair_returns'],old_returns,rtol=0,atol=1.e-14)
    tests = {}
    for t in (.01, 1.):
        angle = 2*np.arcsin(t)
        rare = 1/1024
        history = audit(instrument(angle,0.), [1-rare,rare])
        theory = 4*rare*(RANKS[0]-1)/(D*RANKS[0])*t**2
        assert abs(theory-history['loss']) < 1.e-14
        # An actual product state of two identically prepared three-address packets
        # has exactly half of its probability on the only address receiving the phase.
        single = np.array([2**(-.25),np.sqrt(1-2**(-.5)),0.])
        both = np.kron(single,single)
        returned = both.copy().astype(complex)
        returned[0] *= np.exp(1j*angle)
        overlap = abs(np.vdot(both,returned))**2
        assert abs(overlap - (1-t**2)) < 1.e-12
        # Start faithful; under reuse either memory value visits the rare slot exactly
        # once in two calls. No energy is required to flip this degenerate memory bit.
        for memory in (0,1):
            state = np.kron(both,np.eye(M)[memory])
            twice=instrument(angle,0.)[0]@state
            twice=instrument(angle,0.)[0]@twice
            np.testing.assert_allclose(twice,np.kron(returned,np.eye(M)[memory]),atol=1.e-12)
        history.update(one_call_actual_distance_from_faithful=scalar(rare*t),
                       two_calls_actual_distance_from_faithful=scalar(t),
                       two_call_input_return_probability=scalar(overlap))
        tests[str(t)] = history
    return dict(ideal_declared_work_and_return=exact, rare_sector_examples=tests,
                wrong_work_and_intrablock_phase=audit(instrument(.015,.00022),[.72,.28]))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=(json.dumps(calculate(),indent=2)+'\n').encode()
    out=HERE/'independent_results.json'
    if args.check:
        if out.read_bytes()!=result:
            raise ValueError('Faithful-memory certification replay differs')
    else:
        out.write_bytes(result)
    print('2018 independent',hashlib.sha256(result).hexdigest()[:12])
