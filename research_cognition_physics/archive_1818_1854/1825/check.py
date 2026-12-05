"""One conserved-energy implementation of the real ready split and a thermal supply."""

import argparse
import hashlib
import itertools
import json
import math
import runpy
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
SPEC=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
I=np.eye(2)
X=I[::-1]
Y=np.array([[0,-1j],[1j,0]])
Z=np.diag([1,-1])
NUMBER=np.diag([0,1])
SWAP=np.eye(4)[[0,2,1,3]]
CNOT=np.eye(4)[[0,1,3,2]]


def close(a,b):
    np.testing.assert_allclose(a,b,atol=8e-12,rtol=0)


def tensor(*factors):
    result=np.array([[1]])
    for factor in factors:
        result=np.kron(result,factor)
    return result


def gate_matrix(gate,axes,dims):
    order=list(axes)+[i for i in range(len(dims)) if i not in axes]
    new_dims=[dims[i] for i in order]
    rest=math.prod(new_dims[len(axes):])
    sorted_gate=np.kron(gate,np.eye(rest)).reshape(tuple(new_dims)*2)
    inverse=list(np.argsort(order))
    return sorted_gate.transpose(inverse+[i+len(dims) for i in inverse]).reshape((math.prod(dims),)*2)


def controlled(u):
    return tensor(I-NUMBER,np.eye(len(u)))+tensor(NUMBER,u)


def birth(old):
    u=(np.eye(4)-1j*tensor(Y,X))/np.sqrt(2)
    parent_h=(I+Y)/2
    h=tensor(parent_h,I)
    close(h@u,u@h)
    prep=tensor(I,np.array([[1],[0]]))
    close(u@prep,old["ENCODE"])
    # Rearrangement here compares two input conventions, not a free physical SWAP.
    native=old["V"]@SWAP
    reverse_control=SWAP@CNOT@SWAP
    close(native,u@reverse_control)
    old_defect=float(np.linalg.norm(h@native-native@h,2))
    close(old_defect,1)
    for s in (-1,1):
        vy=np.array([1,s*1j])/np.sqrt(2)
        state=tensor(vy[:,None],np.array([[0],[1]]))
        close(np.vdot(u@state,native@state),0)
    pulse=gate_matrix(u,[0,1],[2]*4)
    read1=gate_matrix(CNOT,[1,2],[2]*4)
    read2=gate_matrix(CNOT,[2,3],[2]*4)
    correction=gate_matrix(controlled(u@u),[2,0,1],[2]*4)
    phase=gate_matrix(Z,[2],[2]*4)
    total=phase@correction@read2@read1@pulse
    h4=tensor(parent_h,np.eye(8))
    close(total@h4,h4@total)
    pair=(np.eye(4)[:,0]+np.eye(4)[:,3])/np.sqrt(2)
    close(total@tensor(I,np.eye(8)[:,[0]]),tensor(I,np.eye(2)[:,[0]],pair[:,None]))
    return old_defect


def finite_supply(cap):
    # List all first-accepted paths, including their actual faulty/retry histories.
    words=["".join(q) for q in itertools.product("01",repeat=3)]
    mass={True:Fraction(),False:Fraction()}
    expected_bits=Fraction()
    for j in range(1,cap+1):
        for word in words:
            prob=Fraction(1,8**j)
            if word==SPEC["reject_tag"]:
                if j==cap: expected_bits+=3*j*prob
            else:
                mass[word in SPEC["true_tags"]]+=prob
                expected_bits+=3*j*prob
    ok=sum(mass.values())
    assert ok==1-Fraction(1,8**cap) and mass[True]/ok==Fraction(2,7)
    assert expected_bits==Fraction(24,7)*ok
    return {"cap_blocks":cap,"success":str(ok),"true_unconditional":str(mass[True]),
            "true_on_success":str(mass[True]/ok),"expected_births_before_stop":str(expected_bits)}


def energy_delivery():
    # Coordinates (boundary, original logical/gapped L, protective memory, fuel).
    # Each two-level material is displayed in its own energy eigenbasis.
    sizes=[7,2,2,2]
    book=runpy.run_path(str(HERE/SPEC["thermal_contact"]))
    carrier=runpy.run_path(str(HERE.parent/"1823"/book["INPUTS"]["previous_boundary_code"]))
    ws=book["embed_pairs"](carrier)
    park=gate_matrix(SWAP,[1,2],sizes)
    preload=gate_matrix(SWAP,[1,3],sizes)
    energies=np.diag(np.repeat([4,6],[2,5]))/2
    h0=tensor(energies,I,I,I)+tensor(np.eye(7),NUMBER,I,I)
    h0+=tensor(np.eye(7),I,NUMBER,I)+tensor(np.eye(7),I,I,NUMBER)
    for v in (park,preload):close(h0@v,v@h0)
    ref=np.diag([.25]*2+[.1]*5)
    e6=0.
    for label in (0,1):
        for pair, w in ws.items():
            if SPEC.get("star_center",0) not in pair: continue
            actual=book["contact"](w,math.pi/2)
            visit=gate_matrix(actual,[0,1],sizes)
            route=park@visit@(preload if label else np.eye(56))@park
            expected=gate_matrix(actual,[0,2],sizes)
            if label: expected=expected@gate_matrix(SWAP,[2,3],sizes)
            close(route,expected)
            close(h0@route,route@h0)
            # Marginal uses an arbitrary, nonenergy-diagonal protected input.
            pstate=np.array([1,1j])/np.sqrt(2)
            initial=tensor(ref,np.outer(pstate,pstate.conj()),I-NUMBER,NUMBER)
            late=route@initial@route.conj().T
            boundary=np.trace(late.reshape(7,8,7,8),axis1=1,axis2=3)
            prob6=float(np.trace(boundary[2:,2:]).real)
            close(prob6,1 if label else .3)
            e6+=prob6*([5/7,2/7][label])/5
    close(e6,.5)
    # A genuine single-excitation SWAP is sensitive to a mismatch of gaps.
    mismatch=tensor(NUMBER,I)+1.4*tensor(I,NUMBER)
    close(np.linalg.norm(SWAP@mismatch-mismatch@SWAP,2),.4)
    return {"six_given_public_ground":"3/10","six_given_public_excitation":"1",
            "six_after_averaging":"1/2","normalized_swap_defect_at_gap_ratio_1p4":"2/5",
            "tested_entire_route_dimension":56}


def check_clock():
    steps=11
    path=np.zeros((steps+1,steps+1))
    for j in range(steps): path[j,j+1]=path[j+1,j]=math.sqrt((j+1)*(steps-j))/4
    eigen,u=np.linalg.eigh(path)
    transition=(u*np.exp(-2j*np.pi*eigen))@u.T
    close(abs(transition[-1,0]),1)
    close(np.linalg.norm(transition[:-1,0]),0)
    return steps


def stationary_right_witness():
    # In Y-eigen coordinates the marker holds the opposite Y eigenvalue.
    # One stationary fair measurement (E0=E1=I/2) saturates the bound.
    code=np.zeros((2,2,2),complex)
    code[0,1,0]=code[1,0,1]=1/np.sqrt(2)  # L, measured leaf, untouched partner
    target=np.eye(2).reshape(4)/np.sqrt(2)
    dephased=sum(np.outer(code[:,s,:].reshape(4),code[:,s,:].reshape(4).conj())
                 for s in range(2))
    score=np.vdot(target,dephased@target).real
    distance=np.sum(abs(np.linalg.eigvalsh(dephased-np.outer(target,target))))/2
    close(score,.5)
    close(distance,.5)
    return str(Fraction(1,2))


def run():
    f=(HERE/SPEC["parent_code"]).resolve()
    sys.path.insert(0,str(f.parent))
    try: old=runpy.run_path(str(f))
    finally: sys.path.pop(0)
    defect=birth(old)
    return dict(parent_code_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                original_full_gate_defect_over_left_gap=round(defect,12),
                native_pulses_per_unlimited_accepted_label="48/7",
                examples=[finite_supply(cap) for cap in (1,SPEC["blocks_in_finite_example"])],
                return_route=energy_delivery(),
                partner_fidelity_stationary_nonzero_right_gap_at_most=stationary_right_witness(),
                tested_clock_length=check_clock())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    out=HERE/"results.json"
    if args.check:
        if result!=json.loads(out.read_text(encoding="utf-8")):
            raise SystemExit("Stored results differ.")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("1825",hashlib.sha256(out.read_bytes()).hexdigest()[:12])
