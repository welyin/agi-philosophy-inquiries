"""Conditional neutral interferometry on r actual positive/negative three-colour pairs."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def permutation(r, order):
    labels = list(itertools.product(range(3),repeat=r))
    indices = {label:i for i,label in enumerate(labels)}
    matrix = np.zeros((3**r,3**r))
    for i, label in enumerate(labels):
        matrix[indices[tuple(label[j] for j in order)], i] = 1
    return matrix


def exterior(r):
    result = np.zeros((3**r,3**r))
    for order in itertools.permutations(range(r)):
        inversions = sum(a > b for i,a in enumerate(order) for b in order[i+1:])
        result += (-1)**inversions * permutation(r,order)
    result /= math.factorial(r)
    return result


def coefficients(k, verify_reader=False):
    moments, joint = [], []
    tensor = np.ones((1,1),complex)
    for r in range(1,4):
        tensor = np.kron(tensor,k)
        mask = exterior(r)
        size = 3**r
        p = math.comb(3,r)/size
        assert np.allclose(mask@mask,mask)
        assert np.isclose(np.trace(mask)/size,p)
        # Colour row and anticolour column comprise the complete paired material.
        reference, signal = np.eye(size)/math.sqrt(size),tensor/math.sqrt(size)
        assert np.isclose(np.linalg.norm(mask@signal)**2,p)
        contrast = np.vdot(mask@reference,mask@signal)/p
        moments.append(contrast)
        read = {}
        for alpha in [0,math.pi/2]:
            amplitude = (reference+np.exp(-1j*alpha)*signal)/2
            plus = np.linalg.norm(mask@amplitude)**2
            assert np.isclose(plus,p*(1+np.real(np.exp(-1j*alpha)*contrast))/2)
            if r == 3 and verify_reader:
                p12 = (np.eye(size)-permutation(r,[1,0,2]))/2
                p23 = (np.eye(size)-permutation(r,[0,2,1]))/2
                first, both = np.linalg.norm(p12@amplitude)**2,np.linalg.norm(p23@p12@amplitude)**2
                assert np.isclose((4*both-first)/3,plus)
            read["real" if alpha==0 else "imag"] = round(float(plus),9)+0.0
        joint.append(read)
    assert np.isclose(moments[0],np.trace(k)/3)
    assert np.isclose(moments[1],np.linalg.det(k)*moments[0].conjugate())
    assert np.isclose(moments[2],np.linalg.det(k))
    return np.array(moments),joint


def run():
    model_a = np.diag([1,1,-1.]).astype(complex)
    model_b = np.diag([1,1j,-1j])
    diagonal = []
    for model in [model_a,model_b]:
        moments,probs = coefficients(model,True)
        diagonal.append({"real_conditional_fringes":[round(float(v.real),9) for v in moments],
                         "joint_positive_port_probabilities":probs})
    omega = np.exp(2j*math.pi/3)
    clock = np.diag([1,omega,omega**2])
    stable,_ = coefficients(clock,True)
    jitter = np.mean([coefficients(omega**j*np.eye(3))[0] for j in range(3)],axis=0)
    assert np.allclose(stable,jitter) and np.allclose(stable,[0,0,1])
    # Genuine SWAP of both complete pairs permutes the positive colours and, separately, the partners.
    pair0 = np.eye(3).ravel()/math.sqrt(3)
    raw=[]
    for k in [clock,np.eye(3)]:
        pair1=k.ravel()/math.sqrt(3)
        matter=np.einsum("ij,kl->ikjl",pair0.reshape(3,3),pair1.reshape(3,3))
        exchanged=matter.transpose(1,0,3,2)
        raw.append(float(np.vdot(matter,exchanged).real))
        assert np.isclose(raw[-1],abs(np.vdot(pair0,pair1))**2)
    rng=np.random.default_rng(1923)
    for _ in range(4):
        u,_ = np.linalg.qr(rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)))
        coefficients(u,True)
    return {"ordered_input_rank3":diagonal,"r_1_2_3_positive_antisym_probabilities":[1.,1/3,1/27],
            "same_fringes_of_fixed_clock_and_source_phase_jitter":[0,0,1],
            "independent_whole_pair_swap_expectations_clock_and_scalar":[round(value,9)+0.0 for value in raw],
            "independent_whole_pair_bright_probabilities_clock_and_scalar":[round((1+value)/2,9) for value in raw]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    wire=json.dumps(result,indent=2)+"\n"
    path=HERE/"independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8"))==result
    else:
        path.write_text(wire,encoding="utf8")
    print("1923 independent",hashlib.sha256(wire.encode()).hexdigest()[:12])
