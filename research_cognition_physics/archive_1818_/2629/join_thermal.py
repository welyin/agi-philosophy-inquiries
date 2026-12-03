"""Reuse the actual phase reference with a tagged old five-state carrier."""
import math
from fractions import Fraction as F
from itertools import product

import numpy as np


def verify(u,v,x,y):
    test=np.arange(1,16).reshape(5,3)+1j*np.arange(1,16)[::-1].reshape(5,3)
    test/=np.linalg.norm(test)
    word_weights=np.array([float(u**(5-sum(w))*v**sum(w)) for w in product(range(2),repeat=5)])
    angles=np.array([0 if sum(w)==0 else x if sum(w)==1 else y for w in product(range(2),repeat=5)])
    e=np.sqrt(word_weights)
    phase=np.exp(1j*angles)
    assert abs(np.vdot(e,e*phase))<1e-13
    source=np.array([np.sqrt(float(u))*e,np.sqrt(float(v))*e*phase])
    # Dimensions: old matter, unknown spectator, reference label, five partners.
    unnormalized=test[:,:,None,None]*source[None,None,:,:]
    reference=np.zeros_like(unnormalized)
    k=min(u,v)
    expected=np.zeros_like(reference)
    for i in range(5):
        g=0 if i<3 else 1
        reference[i,:,g,:]=unnormalized[i,:,g,:]*math.sqrt(float(k/(u if g==0 else v)))
        if g==1:
            reference[i,:,g,:]*=phase.conjugate()
        expected[i,:,g,:]=test[i,:,None]*e
    assert abs(np.linalg.norm(reference)**2-float(k))<1e-13
    assert np.allclose(reference/np.sqrt(float(k)),expected)
    # Partial trace is diagonal for a separately thermalized input, and the old sampler can be re-used.
    p0=float(v); p1=1/5
    def joint(z):
        return np.array([(1-z)/3]*3+[z/2]*2)
    def entropy(p):
        return -sum(p*np.log(p))
    p,q=joint(p0),joint(p1)
    dE=p1-p0
    entropy_gain=float(entropy(q)-entropy(p))
    relative=float(np.dot(q,np.log(q/p)))
    assert abs(math.log(4)*dE-entropy_gain-relative)<1e-13
    return {"same_reference_balanced_admittance":str(k),
            "returned_number_of_neutral_partners":5,
            "finite_exchange_energy_in_gap_units":str(F(1,5)-v),
            "finite_exchange_joint_entropy_gain_nats":round(entropy_gain,12),
            "relative_entropy_remainder_nats":round(relative,12)}
