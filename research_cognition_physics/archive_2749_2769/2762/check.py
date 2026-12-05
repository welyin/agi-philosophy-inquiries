"""Joint recoil flag and Bell instrument, including a spectator reference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def permutation(first, second):
    unitary=np.zeros((8,8))
    for column in range(8):
        bits=list(np.unravel_index(column,(2,2,2)))
        bits[first],bits[second]=bits[second],bits[first]
        unitary[np.ravel_multi_index(bits,(2,2,2)),column]=1
    return unitary


def test(spec, orbital, states):
    st,ss=spec
    beam=np.array([0,1,-1,0])/np.sqrt(2)
    paulis=[np.eye(2),np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]
    cost=(st+ss)*orbital/2
    swap=(st-ss)*orbital/2
    a1,a2=cost
    b1,b2=swap
    front=a1*np.eye(8)+b1*permutation(0,1)
    rear=a2*np.eye(8)+b2*permutation(0,2)
    amplitudes=rear@front@np.kron(np.eye(2),beam[:,None])
    alpha=a2*a1+(a2*b1+b2*a1-b2*b1)/2
    beta=(a2*b1-b2*a1-b2*b1)/2
    contracted=[]
    for index,sigma in enumerate(paulis):
        target=np.kron(sigma,np.eye(2))@beam
        block=np.kron(np.eye(2),target.conj()[None,:])@amplitudes
        assert np.allclose(block,(alpha if index==0 else beta)*sigma)
        contracted.append(block)
    probabilities=np.array([abs(alpha)**2]+[abs(beta)**2]*3)
    for psi in states:
        conditioned=[np.kron(k,np.eye(3))@psi for k in contracted]
        assert np.allclose([np.vdot(x,x).real for x in conditioned],probabilities)
        for j,x in enumerate(conditioned):
            expected=(alpha if j==0 else beta)*psi
            assert np.allclose(np.kron(paulis[j],np.eye(3))@x,expected)
    return {"double_hit_probability":round(float(probabilities.sum()),9),
            "joint_hit_and_singlet":round(float(probabilities[0]),9),
            "early_reference_fidelity":round(float(probabilities[0]/probabilities.sum()),9),
            "optimal_after_one_bit":round(float((probabilities[0]+probabilities[1])/probabilities.sum()),9),
            "after_received_four_outcomes":1.0}


def run():
    data=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    mass=data["target_mass"]
    energy=data["intermediate_energy"]
    k=data["intermediate_momentum"]
    t=data["first_transfer"]
    assert np.isclose(energy,mass)
    s2=(energy+mass)/k
    t2=2*mass/(s2*s2-1)
    momenta=[[t,np.sqrt(t*(2*mass+t)),0,0],[t2,0,0,s2*t2]]
    rng=np.random.default_rng(data["seed"])
    states=rng.normal(size=(8,6))+1j*rng.normal(size=(8,6))
    states/=np.linalg.norm(states,axis=1)[:,None]
    orbital=np.array(data["accepted_orbital_amplitudes"])
    scalar=np.ones(2)
    direct=test((scalar,scalar),orbital,states)
    swapped=test((scalar,-scalar),orbital,states)
    assert direct["double_hit_probability"]==swapped["double_hit_probability"]
    assert direct["early_reference_fidelity"]==1 and swapped["early_reference_fidelity"]==.25
    assert swapped["optimal_after_one_bit"]==.5
    triplet=np.array(data["triplet_magnitudes"])*np.exp(1j*np.array(data["triplet_phases"]))
    singlet=np.array(data["singlet_magnitudes"])*np.exp(1j*np.array(data["singlet_phases"]))
    return {"round":2762,"joint_target_recoils":np.round(momenta,8).tolist(),
            "direct":direct,"two_swaps":swapped,"generic_spin_scattering":test((triplet,singlet),orbital,states)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(),indent=2)+"\n").encode()
    out=HERE/"results.json"
    if args.check:
        assert out.read_bytes()==payload
    else:
        out.write_bytes(payload)
    print("2762 main",hashlib.sha256(payload).hexdigest()[:12])
