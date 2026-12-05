"""Three previously calibrated singlet relays sharing a moving two-state orientation."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent
ORDERS=list(itertools.permutations(range(3)))


def exchange_matrices():
    columns=np.eye(27).reshape(3,3,3,27)
    return {p:columns.transpose(*p,3).reshape(27,27) for p in ORDERS}


def standard_code():
    matrices=exchange_matrices()
    identity=np.eye(27)
    even=sum(matrices.values())/6
    odd=sum((-1)**sum(p[i]>p[j] for i in range(3) for j in range(i+1,3))*m
            for p,m in matrices.items())/6
    standard=identity-even-odd
    s12=matrices[(1,0,2)]
    s23=matrices[(0,2,1)]
    minus=standard@(identity-s12)/2
    plus=standard@(identity+s12)/2
    values,vectors=np.linalg.eigh(minus)
    left=vectors[:,values>0.5]
    right=(2/math.sqrt(3))*plus@s23@left
    assert left.shape==(27,8)
    assert np.linalg.norm(right.T@right-np.eye(8))<1e-12
    return left,right


def single_lane(oriented_bond,half_time,native):
    low,right=native["bond_maps"](oriented_bond,np.eye(3))
    generator=low@low.conj().T+right@right.conj().T
    energies,vectors=np.linalg.eigh(generator)
    step=(vectors*np.exp(1j*half_time*energies))@vectors.conj().T
    return step,low


def branches(config):
    native=runpy.run_path(str(HERE.parent/"2070/check.py"))
    turn=np.diag(np.exp(1j*math.pi*np.array(config["address_phases_over_pi"])))
    first,ready=single_lane(np.eye(3),math.pi*config["half_time_over_pi"],native)
    second,_=single_lane(turn,math.pi*config["half_time_over_pi"],native)
    steps=[first,second]
    mixing=config["mixer_angle_over_pi"]*math.pi
    evolution=np.array([[np.cos(mixing),-1j*np.sin(mixing)],
                        [-1j*np.sin(mixing),np.cos(mixing)]])
    overall=[]
    for final in range(2):
        total=np.zeros((27**3,27),dtype=complex)
        for initial in range(2):
            one=steps[final]@steps[initial]@ready
            total+=evolution[final,initial]*np.kron(np.kron(one,one),one)/math.sqrt(2)
        overall.append(total.reshape(9,3,9,3,9,3,27).transpose(0,2,4,1,3,5,6)
                       .reshape(9,9,9,27,27))
    return overall


def score(components, left, right):
    # Half of a logical Bell pair in each input column, averaged over eight
    # gauge copies. Output logical Bell projector also accepts any gauge copy.
    incoming=np.column_stack([left,right])
    success=0.0
    overlap=0.0
    for v in components:
        state=v.reshape(-1,27,27)@incoming
        minus_part=state[:,:,:8]
        plus_part=state[:,:,8:]
        success+=float(np.vdot(state,state).real/16)
        bra=(left.T@minus_part+right.T@plus_part)/2
        overlap+=float(np.vdot(bra,bra).real/8)
    return success,overlap


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    left,right=standard_code()
    all_parts=branches(cfg)
    symmetric=[sum(v.transpose(*p,3,4) for p in ORDERS)/6 for v in all_parts]
    total,f=score(all_parts,left,right)
    prob,joint=score(symmetric,left,right)
    assert abs(total-1)<1e-12
    assert abs(joint-prob)<1e-12 and 0 < prob < 1
    assert f < 1-1e-5
    # With a stationary shared orientation each successful relay leaves an
    # identical residual pair in each lane. No port test is lost.
    frozen,frozen_f=score(branches({**cfg,"mixer_angle_over_pi":0}),left,right)
    assert abs(frozen-1)<1e-12 and abs(frozen_f-1)<1e-12
    p_birth=(3/8)**3
    return {key:round(value,11) for key,value in dict(
        old_partner_standard_sector=16/27,
        residual_symmetric_probability=prob,
        joint_logical_bell_and_symmetric=joint,
        logical_bell_without_reading_residuals=f,
        logical_bell_given_symmetric=joint/prob,
        unchanged_coordinate_logical_bell=frozen_f,
        born_six_pairs_and_both_filters=(p_birth**2)*(16/27)*prob).items()}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    path=HERE/"results.json"
    if args.check:
        assert json.loads(path.read_bytes())==result
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
