"""Finite unoriented spin references for a nondestructive, heralded YY trigger."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from math import sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def projector(state):
    return np.outer(state,state.conj())


def pulse_and_reader():
    # Data labels 0=S, 1..3=Cartesian triplet. Two labelled spin-one tokens.
    basis=np.eye(36).reshape(4,3,3,36)
    unitary=np.zeros((36,36))
    for d,a,b in itertools.product(range(4),range(3),range(3)):
        out=(d,a,b) if d==0 else (1+b,a,d-1)
        unitary += np.outer(basis[out],basis[d,a,b])
    assert np.allclose(unitary.T@unitary,np.eye(36))
    contraction=np.kron(np.eye(4),np.eye(3).reshape(1,9)/sqrt(3))
    return unitary,contraction


def spin_basis():
    upup,updn,dnup,dndn=np.eye(4)
    return np.column_stack(((updn-dnup)/sqrt(2),(dndn-upup)/sqrt(2),
                            1j*(upup+dndn)/sqrt(2),(updn+dnup)/sqrt(2)))


def analyser(n,m,unitary,read):
    incoming=np.kron(np.eye(4),np.kron(n,m)[:,None])
    actual=read@unitary@incoming
    expected=np.zeros((4,4))
    expected[0,0]=n@m
    expected[1:,1:]=np.outer(m,n)
    assert np.allclose(actual,expected/sqrt(3))
    return actual


def real_axes():
    # This finite quadrature integrates all moments needed here (degrees <=4).
    axes=list(np.eye(3))+list(-np.eye(3))
    cube=[np.array(x)/sqrt(3) for x in itertools.product((-1,1),repeat=3)]
    points=[(x,2/5/6) for x in axes]+[(x,3/5/8) for x in cube]
    assert np.allclose(sum(w*projector(x) for x,w in points),np.eye(3)/3)
    assert abs(sum(w*x[1]**4 for x,w in points)-1/5)<1e-14
    return points


def round_pairs(unitary,read):
    # Purification of the two-dimensional original allowed code.
    s,y=np.eye(4)[:,0],np.eye(4)[:,2]
    root=(np.kron(s,[1,0])+np.kron(y,[0,1]))/sqrt(2)
    points=real_axes()
    programs={"registered_y":[(np.eye(3)[1],np.eye(3)[1],1)],
              "common_hidden_axis":[(n,n,w) for n,w in points],
              "independent_hidden_axes":[(n,m,w*z) for n,w in points for m,z in points]}
    result={}
    for name, trials in programs.items():
        rho=np.zeros((8,8))
        for n,m,w in trials:
            k=analyser(n,m,unitary,read)
            rho+=w*projector(np.kron(k,np.eye(2))@root)
        p=np.trace(rho)
        f=root@rho@root/p
        expected={"registered_y":(1/3,1),"common_hidden_axis":(2/9,7/10),
                  "independent_hidden_axes":(1/9,1/2)}[name]
        assert np.allclose([p,f],expected)
        result[name]=dict(trigger=round(float(p),12),conditional_partner=round(float(f),12))
        if name=="registered_y":
            singlet=np.kron(projector(s),np.eye(2))
            triplet=np.eye(8)-singlet
            recorded=singlet@rho@singlet+triplet@rho@triplet
            assert np.allclose(np.trace(recorded),p)
            assert np.allclose(root@recorded@root/p,1/2)
            result["registered_y_hidden_which_spin_sector"]=dict(
                trigger=round(float(p),12),conditional_partner=0.5)
    return result


def run():
    unitary,read=pulse_and_reader()
    spin=spin_basis()
    pauli_y=np.array([[0,-1j],[1j,0]])
    wanted=(np.eye(4)-np.kron(pauli_y,pauli_y))/2
    n=np.eye(3)[1]
    assert np.allclose(spin@analyser(n,n,unitary,read)@spin.conj().T,wanted/sqrt(3))
    # Mixed dark input columns for ANY physical real axis span all traceless matrices.
    orthogonal=[]
    for n,_ in real_axes():
        dark=np.eye(3)-projector(n)
        orthogonal.extend(np.kron(n,v) for v in dark)
    assert np.linalg.matrix_rank(orthogonal,tol=1e-10)==8
    assert np.allclose(np.array(orthogonal)@np.eye(3).reshape(9),0)
    # Test invariance for rotations about two independent axes.
    for i,j in [(0,1),(1,2)]:
        rot=np.eye(3)
        rot[i,i]=rot[j,j]=0.8
        rot[i,j],rot[j,i]=-0.6,0.6
        data_rot=np.eye(4)
        data_rot[1:,1:]=rot
        combined=np.kron(data_rot,np.kron(rot,rot))
        assert np.allclose(combined@unitary,unitary@combined)
        assert np.allclose(read@combined,data_rot@read)
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    source=json.loads((HERE/cfg["occupancy_source"]).read_bytes())
    budgets={}
    for name in ("fixed_kinetic_offsets","enabled_two_packet_kinetic_exchange"):
        q=Fraction(source[name]["kinetic_high_count_0_1_2_from_two_meters"][2])
        budgets[name]=dict(two_high_and_program_ready_bright=str(q/3),
                           two_high_and_program_ready_pi_over_three=str(q/4))
    return dict(aligned_click_factor="1/3",one_reference_dark_span_dimension=8,
                rotation_invariant_minimax_effect_error="1/2",reference_histories=round_pairs(unitary,read),
                inventory_rates_given_supplied_program=budgets)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(run(),indent=2,sort_keys=True)+"\n").encode()
    f=HERE/"independent_results.json"
    if args.check:
        assert f.read_bytes()==raw,"stored reference test differs"
    else:
        f.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
