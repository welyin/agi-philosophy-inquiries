"""Compile a paid dual-rail partial exchange, including the rejected parent/partner branch."""
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import runpy
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
I=np.eye(2,dtype=complex)
Z=np.diag([1,-1])
X=np.array([[0,1],[1,0]])
Y=np.array([[0,-1j],[1j,0]])
H=(X+Z)/math.sqrt(2)

def close(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=3e-12)

def compile_exchange(angle, swap):
    dim=len(swap)
    identity=np.eye(dim)
    ctrl=np.block([[identity,0*swap],[0*swap,swap]])
    phase_read=np.kron(H,identity)@ctrl@np.kron(H,identity)
    phase=np.kron(np.diag(np.exp(-1j*angle*np.array([1,-1]))),identity)
    joint=phase_read@phase@phase_read
    close(joint[dim:,:dim],0)
    close(joint[:dim,:dim],math.cos(angle)*identity-1j*math.sin(angle)*swap)
    return joint[:dim,:dim]

def spin_columns(axis,sign):
    val,vectors=np.linalg.eigh(axis)
    return vectors[:,list(val.astype(int)).index(sign)],vectors[:,list(val.astype(int)).index(-sign)]

def material_read(angles,swap,axis,sign):
    good,bad=spin_columns(axis,sign)
    load=np.kron(I,good[:,None])
    read=np.kron(I,good.conj()[None,:])
    flip=np.kron(I,bad.conj()[None,:])
    accept=I.copy()
    losses=[]
    for angle in angles:
        u=compile_exchange(angle,swap)
        losses.append(flip@u@load@accept)
        accept=read@u@load@accept
    return accept, losses, good, bad

def choi(K):
    ent=K.T.flatten()/math.sqrt(2)
    return np.outer(ent,ent.conj())

def run():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    src=runpy.run_path(str(HERE/cfg["source"]))
    birth=json.loads((HERE/cfg["birth_inputs"]).read_bytes())
    columns,_,_=src["born_records"](birth)
    for s,column in enumerate(columns):
        quartet=column@column.conj().T
        signs=(s,s,1-s,1-s)
        target_index=np.ravel_multi_index(signs,(2,)*4)
        close(quartet,np.diag(np.eye(16)[target_index]))
    words=[list(s) for s in product(range(2),repeat=4) if sum(s)==2]
    p=src["permute_compact"](words,0,2)@src["permute_compact"](words,1,3)
    # Same hardware D=(13)(24), four states hold one excitation in each equal-spectrum pair.
    idx=[words.index(list(s+t)) for s in [(0,1),(1,0)] for t in [(0,1),(1,0)]]
    swap=p[np.ix_(idx,idx)]
    close(swap@swap,np.eye(4))
    close(swap,np.eye(4).reshape(2,2,4).swapaxes(0,1).reshape(4,4))
    alpha=cfg["Xi_minus"]["alpha"][0]
    phi=cfg["Xi_minus"]["phi"][0]
    sgn=1 if alpha>0 else -1
    k=math.sqrt((1-abs(alpha))/(1+abs(alpha)))
    theta=math.acos(math.sqrt(k))
    sum_angle=-sgn*phi
    span=math.acos(2*k-math.cos(sum_angle))
    pair=[(sum_angle+span)/2,(sum_angle-span)/2]
    p_return=(1+k*k)/2
    counts={}
    for tag,angles,target_phase in [("one", [math.acos(k)], -sgn*math.acos(k)),
                                    ("opposite",[theta,-theta],0),
                                    ("general_two",pair,phi)]:
        normalized=[]
        first_loss=[]
        for axis in (X,-X,Y,-Y,Z,-Z):
            keep,lost,f,w=material_read(angles,swap,axis,sgn)
            pf=np.outer(f,f.conj())
            pw=I-pf
            target=np.exp(1j*sgn*target_phase)*pf+k*pw
            close(choi(keep),choi(target))
            close(sum(choi(m) for m in lost),(1-k*k)*choi(np.outer(f,w.conj())))
            close(keep.conj().T@keep+sum(m.conj().T@m for m in lost),I)
            normalized.append(keep.conj().T@keep/6)
            first_loss.append(np.trace(lost[0].conj().T@lost[0]).real/2)
        close(sum(normalized),p_return*I)
        counts[tag]=dict(pulse_angles=[round(x,9) for x in angles],
                         phi=round(target_phase,9),
                         gamma=round(math.sqrt(1-alpha*alpha)*math.cos(target_phase),9),
                         first_failure_absolute=round(float(np.mean(first_loss)),9))
    match=math.sqrt(1-alpha*alpha)*math.cos(phi)
    assert match-(1-abs(alpha))>0.30
    amax=abs(alpha)+sum(cfg["Xi_minus"]["alpha"][1:])
    amin=abs(alpha)-sum(cfg["Xi_minus"]["alpha"][1:])
    pmax=abs(phi)+sum(cfg["Xi_minus"]["phi"][1:])
    gap_floor=math.sqrt(1-amax*amax)*math.cos(pmax)-(1-amin)
    phase_boxes={name:(abs(cfg[name]["phi"][0])/sum(cfg[name]["phi"][1:])) for name in ("Xi_minus","anti_Xi_plus")}
    other=cfg["anti_Xi_plus"]["alpha"]
    cp_width=abs(other[0]+alpha)/(sum(cfg["Xi_minus"]["alpha"][1:])+sum(other[1:]))
    return dict(retained_per_loaded_round=round(p_return,9), total_failure=round(1-p_return,9),
                empirical_central_gamma=round(match,9), one_contact_gamma_gap=round(match-(1-abs(alpha)),9),
                lower_gap_in_marginal_parameter_box=round(gap_floor,9), circuits=counts,
                alpha_conjugation_overlap_width_factor=round(cp_width,7),
                phase_zero_offset_per_sum_of_reported_errors={n:round(z,7) for n,z in phase_boxes.items()})

if __name__=="__main__":
    out=HERE/"results.json"
    result=run()
    if "--check" in sys.argv:
        assert json.loads(out.read_bytes())==result
    else:
        with out.open("x",encoding="utf8") as f:
            json.dump(result,f,indent=2)
            f.write("\n")
    print("2102 material exchange, direction and partner",hashlib.sha256(out.read_bytes()).hexdigest()[:12])
