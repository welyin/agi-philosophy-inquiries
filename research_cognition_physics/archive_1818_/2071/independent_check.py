"""Trace out the departed carrier and optimize the first-input readout on the remnants."""
import argparse
import hashlib
import json
from math import pi, sqrt
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent


def reduced_output(matrix, address, d):
    state=matrix[:,address].reshape(d*d,d)
    return state@state.conj().T, (state.T@state.conj())


def distance(left,right):
    return float(np.sum(abs(np.linalg.eigvalsh(left-right)))/2)


def calculate():
    native=runpy.run_path(str(HERE.parent/"2070/check.py"))
    rows={}
    d=3
    left,right=native["bond_maps"](np.eye(d),np.eye(d))
    for name,r in [("ideal",0),("half",0.5),("partner_0.9999",9/80000),
                   ("idle",1)]:
        tau=np.arccos(sqrt(r))
        matrix=native["evolved"](left,right,1,1,d*tau)
        env0,c0=reduced_output(matrix,0,d)
        env1,c1=reduced_output(matrix,1,d)
        expected=(d-1)*r/d+sqrt(r*r/d**2+2*r*(1-r)/d)
        assert abs(distance(env0,env1)-expected)<1e-12
        a0=np.trace(env0.reshape(d,d,d,d),axis1=1,axis2=3)
        a1=np.trace(env1.reshape(d,d,d,d),axis1=1,axis2=3)
        assert abs(distance(a0,a1)-r)<1e-12
        assert abs(distance(c0,c1)-(1-r))<1e-12
        rows[name]=dict(partner_test=round(1-(1-d**-2)*r,12),
                        remaining_pair_distance=round(expected,12),
                        best_equal_prior_first_address_success=round((1+expected)/2,12),
                        first_end_only_distance=round(r,12))
    # Sensitivity to the coherent axial sign (tau vs pi-tau), always for the
    # same input address; the departure and both one-end states are identical.
    others=[native["evolved"](left,right,1,1,d*t) for t in (pi/4,3*pi/4)]
    e0,c0=reduced_output(others[0],0,d)
    e1,c1=reduced_output(others[1],0,d)
    assert distance(c0,c1)<1e-12
    expected=sqrt(d-1)/d
    assert abs(distance(e0,e1)-expected)<1e-12
    return {"old_input_address":rows,"same_input_opposite_phase":
            {"joint_distance":round(expected,12),"departure_distance":0,
             "any_later_receiver_distance_at_most":round(expected,12)}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    path=HERE/"independent_results.json"
    if args.check:
        assert json.loads(path.read_bytes())==result
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
