"""Test a four-corner interaction using only local readouts; inspect partner continuity."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np


def address(weight):
    singlet = np.array([0,1,-1,0],dtype=complex)/np.sqrt(2)
    s = np.outer(singlet,singlet.conj())
    return weight*s + (1-weight)*(np.eye(4)-s)/3


def histories(weight):
    diag = np.diag(address(weight)).real
    all_out = []
    for switch in range(2):
        for sign_pair in range(4):
            equal = sign_pair in (0,3)
            meet = equal == bool(switch)
            all_out.append((diag[sign_pair]/2,meet,meet and equal))
    return all_out


def receipt(wa,wd,veto):
    p = 0.
    for (a,met_a,mem),(b,met_d,trigger) in product(histories(wa),histories(wd)):
        if met_a and met_d and not (veto and mem and trigger):
            p += a*b
    return p/256


def swap(i,j):
    out = np.zeros((8,8))
    for col in range(8):
        bits = list(f"{col:03b}")
        bits[i],bits[j]=bits[j],bits[i]
        out[int("".join(bits),2),col]=1
    return out


def partial(op,t):
    return np.cos(t)*np.eye(8)+1j*np.sin(t)*op


def partner_experiment():
    inputs=np.eye(8).reshape(-1)/np.sqrt(8)
    processed=np.kron(partial(swap(0,1),np.pi/5),np.eye(8)) @ inputs
    before=np.outer(processed,processed.conj())
    traveler=np.trace(before.reshape(2,32,2,32),axis1=1,axis2=3)
    assert np.allclose(traveler,np.eye(2)/2)
    rest=np.trace(before.reshape(2,32,2,32),axis1=0,axis2=2)
    replacement=np.kron(np.eye(2)/2,rest)
    onward=np.kron(partial(swap(0,2),np.pi/7),np.eye(8))
    diff=onward @ (before-replacement) @ onward.conj().T
    distance=np.sum(abs(np.linalg.eigvalsh(diff)))/2
    assert abs(distance-.75)<1e-12
    position_a=np.array([1.,0.]); position_d=np.array([0.,1.])
    moved=np.kron(np.array([[0.,1.],[1.,0.]]),onward)@np.kron(position_a,processed)
    assert np.allclose(moved,np.kron(position_d,onward@processed))
    return round(float(distance),10)


def compute():
    corners={}
    differences=[]
    for a,d in product((0,1),repeat=2):
        standard,remembered=receipt(a,d,False),receipt(a,d,True)
        delta=standard-remembered
        assert abs(delta-((1-a)*(1-d)/(9*256)))<1e-14
        corners[f"{a}{d}"]=[round(standard,12), round(remembered,12)]
        differences.append(delta)
    errors=[]
    for x in [.11,.31,.69,.98]:
        for y in [.04,.23,.85,.94]:
            for use_veto in (False,True):
                interpolated=sum((x if a else 1-x)*(y if d else 1-y)*receipt(a,d,use_veto)
                                 for a,d in product((0,1),repeat=2))
                errors.append(abs(interpolated-receipt(x,y,use_veto)))
    assert max(errors)<1e-14
    return {"round":2701,"corners_without_and_with_memory_veto":corners,
            "one_unmeasured_corner_contrast":round(float(max(differences)),12),
            "two_time_interpolation_error_12dp":round(float(max(errors)),12),
            "late_local_clone_joint_trace_distance":partner_experiment(),
            "single_site_initial_memory":0,"common_window_and_travel":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    path=Path(__file__).with_name("independent_results.json")
    result=compute()
    if check:
        assert json.loads(path.read_text(encoding="utf-8"))==result
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2701 independent PASS",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
