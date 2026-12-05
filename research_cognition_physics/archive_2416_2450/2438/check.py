"""Verify the conditional bond gates on the actual j=0 space, both paid routes and later meter."""
import argparse
import hashlib
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def exchange(i, j):
    matrix = np.zeros((16,16))
    for n in range(16):
        bits = list(f"{n:04b}")
        bits[i],bits[j] = bits[j],bits[i]
        matrix[int("".join(bits),2),n] = 1
    return matrix


def rotate(g, ang):
    return np.cos(ang)*np.eye(len(g))-1j*np.sin(ang)*g


def bit_gate(n, source, dest):
    gate = np.zeros((2**n,2**n))
    for i in range(2**n):
        bits = list(map(int, f"{i:0{n}b}"))
        bits[dest] ^= bits[source]
        gate[int("".join(map(str,bits)),2),i] = 1
    return gate


def ideal_tensor():
    # (source,early,late,input) in logical Y-basis
    out = np.zeros((2,2,2,2))
    for t,a in product(range(2),repeat=2):
        out[t,a,t^a,t] = 1/np.sqrt(2)
    return out


def verify_routes():
    h = np.array([[1,1],[1,-1]])/np.sqrt(2)
    expected = ideal_tensor()
    input_blocks=[]
    input_long=[]
    for t in range(2):
        two=np.zeros((2,2,2))
        two[t,:,0]=h[:,0]
        input_blocks.append(two.ravel())
        three=np.zeros((2,2,2,2))
        three[t,:,0,0]=h[:,0]
        input_long.append(three.ravel())
    gates = [bit_gate(3,1,0),bit_gate(3,0,2),bit_gate(3,1,0)]
    iso = gates[2]@gates[1]@gates[0]@np.array(input_blocks).T
    assert np.allclose(iso.reshape(2,2,2,2),expected)
    def real_swap(i,j):
        a,b=bit_gate(4,i,j),bit_gate(4,j,i)
        return a@b@a
    route = (bit_gate(4,0,2) @ real_swap(3,2) @ real_swap(0,3)
             @ bit_gate(4,1,0) @ real_swap(0,3))
    three = (route @ np.array(input_long).T).reshape(2,2,2,2,2)
    assert np.allclose(three[:,:,:,0,:],expected) and np.allclose(three[:,:,:,1,:],0)
    for a,c in product(range(2),repeat=2):
        outcome=expected[:,a,c,:]
        assert np.allclose(outcome, np.diag([int(a^c==0),int(a^c==1)])/np.sqrt(2))
        xx=np.einsum("tijr,i,j->tr",expected,h[:,a],h[:,c])
        correct=np.diag([1,(-1)**a])
        assert np.allclose(correct@xx,(np.eye(2)/np.sqrt(2) if a==c else 0))
    return expected


def check_material():
    eye=np.eye(16)
    h=sum((eye-exchange(i,j))/2 for i in range(4) for j in range(i+1,4))
    vals,basis=np.linalg.eigh(h)
    q=basis[:,np.isclose(vals,3)]
    project=lambda op: q.conj().T@op@q
    p,r=exchange(0,1),exchange(1,2)
    pa,ra=project(p),project(r)
    x=(2*ra+pa)/np.sqrt(3)
    y=1j*(pa@ra-ra@pa)/np.sqrt(3)
    # first rotate about P then about R; Pauli vector axes use P=z, X=x
    n=np.array([np.sqrt(3)/2,0,-.5])
    target=np.array([1,0,0])
    first=math.acos((2*np.sqrt(3)-1)/3)
    v=np.array([n[0]*np.cos(first),n[0]*np.sin(first),n[2]])
    second=math.atan2(n@np.cross(v,target),v@target-(n@target)**2)
    dressing=rotate(r,second/2)@rotate(p,first/2)
    dressed=dressing@r@dressing.conj().T
    assert np.allclose(dressed@q,q@x)
    assert np.allclose(dressed@p@q,1j*q@y)
    zero=np.array([[1,0],[0,0]])
    one=np.diag([0,1])
    had=np.array([[1,1],[1,-1]])/np.sqrt(2)
    cp=np.kron(zero,np.eye(2))+np.kron(one,pa)
    cx=np.kron(zero,np.eye(2))+np.kron(one,x)
    phase=np.kron(np.diag([1,-1j]),np.eye(2))
    hs=np.kron(had,np.eye(2))
    reverse=hs@phase@cx@cp@hs
    wanted=np.kron(np.eye(2),(np.eye(2)+y)/2)+np.kron(np.array([[0,1],[1,0]]),(np.eye(2)-y)/2)
    assert np.allclose(reverse,wanted)
    pair=np.array([0,1,-1,0])/np.sqrt(2)
    seed=q.T@np.kron(pair,pair)
    registered=[]
    for sign in (1,-1):
        orig=rotate(ra,sign*np.pi/4)@seed
        y0=float(np.vdot(orig,y@orig).real)
        assert np.isclose(y0,-sign*np.sqrt(3)/2)
        items=[]
        for t in range(2):
            pr=(np.eye(2)+(-1)**t*y)/2
            output=pr@orig
            probability=np.linalg.norm(output)**2
            post=rotate(pa,np.pi/4)@output/np.sqrt(probability)
            variance=4-2*np.vdot(post,ra@post).real
            assert np.isclose(variance,4-(-1)**t*np.sqrt(3))
            items.append({"t":t,"probability":round(float(probability),11),
                          "conditional_ruler_variance":round(float(variance),11)})
        registered.append({"sign":sign,"outcomes":items})
    return first/2,second/2,registered


def compute():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    old=[json.loads((HERE/cfg[k]).read_bytes()) for k in ("parent_source","parent_meter","parent_split")]
    assert old[0]["joint_input_success"]=="1/3" and old[2]["single_trial_sharp_read_probability_per_admitted_root"]=="1/2"
    assert old[1]["two_cases"][0]["displacement_correlation"] == -.625
    verify_routes()
    a,b,data=check_material()
    d=cfg["dimension_through_one_pass_cut"]
    eps=cfg["test_tolerance_local_symmetric_bit_flips"]
    correct=(1-eps)**2+eps**2
    assert correct>d/4
    return {"round":2438,"calibrated_bond_pulse_angles":[round(a,11),round(b,11)],
            "two_charged_rails_early_revisited_success":"1","ideal_fraction_per_fully_addressed_root":"1/3",
            "three_charged_rails_early_one_interaction_success":"1","idle_auxiliary_dual_rail_logical_value":0,
            "source_readout_history":data,"uniform_four_messages_limit":d/4,
            "two_independent_label_flips_parity_correct":round(correct,8),
            "partner_erasure_two_allowed_XX_outcomes":["++","--"]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(compute(),ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
    target=HERE/"results.json"
    if args.check or target.exists():
        assert target.read_bytes()==data
    else:
        with target.open("xb") as stream:
            stream.write(data)
    print("2438 primary",hashlib.sha256(data).hexdigest()[:12])


if __name__=="__main__":
    main()
