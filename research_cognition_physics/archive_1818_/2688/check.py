"""A cyclic programmable reflection used repeatedly without resetting the program."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def repeated_vector(vector, count):
    output = np.array([1.0])
    for _ in range(count):
        output = np.kron(output,vector)
    return output


def shift(tensor, active, amount):
    axes = list(range(tensor.ndim))
    for j,axis in enumerate(active):
        axes[axis] = active[(j+amount) % len(active)]
    return tensor.transpose(axes)


def reflect(tensor, active):
    average = sum(shift(tensor,active,j) for j in range(len(active)))/len(active)
    return tensor-2*average


def address_check():
    # Independently execute the two Hadamard layers, controlled shift, flip and inverse.
    rng = np.random.default_rng(2688)
    v = rng.normal(size=16)+1j*rng.normal(size=16)
    v = (v/np.linalg.norm(v)).reshape((2,)*4)
    H = np.array([[1,1],[1,-1]])/math.sqrt(2)
    walsh = np.kron(H,H)
    address = np.zeros((4,2,2,2,2),complex)
    address[0] = v
    for inverse in (False,True):
        address = np.einsum("ij,j...->i...",walsh,address)
        address = np.stack([shift(slot,list(range(4)), -i if inverse else i)
                            for i,slot in enumerate(address)])
        address = np.einsum("ij,j...->i...",walsh,address)
        if not inverse:
            address[0]*=-1
    assert np.linalg.norm(address[1:])<2.e-12
    assert np.linalg.norm(address[0]-reflect(v,list(range(4))))<2.e-12


def round_float(x):
    return float(f"{x:.9g}") if abs(x)>2.e-12 else 0.


def trial(N, K, one):
    M = N+1
    target = np.eye(2,dtype=complex)-2*np.outer(one,one.conj())
    partner_d = 2**K
    source = repeated_vector(one,N)
    partner = np.eye(partner_d,dtype=complex).reshape(-1)/math.sqrt(partner_d)
    tensor = np.kron(partner,source).reshape((2,)*(2*K+N))
    for k in range(K):
        tensor = reflect(tensor,[k,*range(2*K,2*K+N)])
    state = tensor.reshape(partner_d**2,-1)
    compiled = np.array([[1.]])
    for _ in range(K):
        compiled = np.kron(compiled,target)
    wanted = compiled.reshape(-1)/math.sqrt(partner_d)
    returned = state@source.conj()
    reduction = state@state.conj().T
    distance = np.abs(np.linalg.eigvalsh(reduction-np.outer(wanted,wanted.conj()))).sum()/2
    # Orthogonal projection is stable even at small error.
    full_distance = np.linalg.norm(state-np.vdot(wanted,returned)*np.outer(wanted,source))
    wrong_packet = 1-np.vdot(returned,returned).real
    assert abs(np.linalg.norm(state)-1)<2.e-12
    assert np.linalg.norm(returned-wanted)<=2*K*K/M+2.e-12
    assert full_distance <= min(1.,2*K/math.sqrt(M))+2.e-12
    assert distance <= min(1.,4*K*K/M)+2.e-12
    return {"N":N,"K":K,"entangled_input_trace_distance":round_float(distance),
            "complete_program_return_distance":round_float(full_distance),
            "wrong_initial_packet_probability":round_float(wrong_packet)}


def single_orthogonal(N, one):
    M=N+1
    two=np.array([-one[1].conjugate(),one[0].conjugate()])
    source=repeated_vector(one,N)
    original=np.kron(two,source).reshape((2,)*M)
    new=reflect(original,list(range(M))).reshape(2,-1)
    wrong=np.linalg.norm(one.conj()@new)**2
    assert abs(wrong-4*N/M**2)<2.e-12
    assert abs(np.linalg.norm(new-np.outer(two,source))-2/math.sqrt(M))<2.e-12
    return {"N":N,"wrong_business_probability":round_float(wrong)}


def run():
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    one = np.array(data["reference_logical_amplitudes"],complex)
    one[1] *= np.exp(1j*data["reference_relative_phase"])
    assert abs(np.linalg.norm(one)-1)<data["input_check_tolerance"]
    address_check()
    sectors = [trial(n,k,one) for n in data["reference_sizes"] for k in data["sequential_data_sizes"]]
    allocation=[]
    for k,epsilon in data["tolerances"]:
        M=2**math.ceil(math.log2(4*k*k/epsilon))
        assert 4*k*k/M<=epsilon and 4*k*k/(M/2)>epsilon
        allocation.append(dict(K=k,required_error=epsilon,
                               sufficient_program_copies=M-1,address_bits=M.bit_length()-1))
    return {"round":2688,"entangled_data_with_one_reused_packet":sectors,
            "orthogonal_one_use_checks":[single_orthogonal(n,one) for n in data["reference_sizes"]],
            "sufficient_supply":allocation,"cyclic_address_returned":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    payload=json.dumps(result,indent=2)+"\n"
    path=HERE/"results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf8")) != result:
            raise SystemExit("2688 numerical replay differs")
    else:
        path.write_text(payload,encoding="utf8")
    print("2688 main PASS",hashlib.sha256(payload.encode()).hexdigest()[:12])
