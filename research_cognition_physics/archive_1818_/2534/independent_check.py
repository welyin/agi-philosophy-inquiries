"""Conserved-center cut, partner and exchange diagnostics for a neutral spinor."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def check():
    eps=np.array([[0,1],[-1,0.]])
    # General SU(2), plus opposite nonzero hypercharges on L and H.
    a=.4+.3j
    b=np.sqrt(1-abs(a)**2)*np.exp(.23j)
    u=np.array([[a,b],[-b.conjugate(),a.conjugate()]])
    left=np.exp(-3*.71j)*u
    higgs=np.exp(3*.71j)*u
    assert np.allclose(left.T@eps@higgs,eps)
    x=np.array([[0.,1],[1,0.]])
    z=np.diag([1.,-1.])
    flip=np.kron(x,x)
    center=np.kron(z,z)
    assert np.allclose(flip@center,center@flip)
    saved=[]
    for population in (.23,.5):
        psi=np.zeros((2,2,2),complex) # C,export,partner; export initially even
        psi[0,0,0]=math.sqrt(population)
        psi[1,0,1]=math.sqrt(1-population)
        expected=np.diag([math.sqrt(population),math.sqrt(1-population)])
        for theta in (0.,math.pi/6,math.pi/2):
            unit=np.cos(theta)*np.eye(4)-1j*np.sin(theta)*flip
            state=(unit@psi.reshape(4,2)).reshape(2,2,2)
            odd=np.linalg.norm(state[:,1,:])**2
            old=sum(abs(np.vdot(expected,state[:,o,:]))**2 for o in range(2))
            assert abs(old+odd-1)<1e-13
            if population==.5:
                assert np.allclose(state.reshape(2,4)@state.reshape(2,4).conj().T,np.eye(2)/2)
                saved.append([round(odd,10),round(old,10)])
    # Independent first-quantized, two-particle scattering with spin/shape overlap.
    vals={}
    for T in (.45,.5,.55):
        split=np.array([[math.sqrt(T),1j*math.sqrt(1-T)],
                        [1j*math.sqrt(1-T), math.sqrt(T)]])
        port=np.kron(split,np.eye(2))
        for overlap in (.8,1.):
            one=np.array([1.,0,0,0])
            two=np.array([0.,0,math.sqrt(overlap), math.sqrt(1-overlap)])
            for sign,name in ((-1,"fermion"),(1,"boson")):
                pair=(np.kron(one,two)+sign*np.kron(two,one))/math.sqrt(2)
                scattered=(np.kron(port,port)@pair).reshape(4,4)
                coincidence=np.linalg.norm(scattered[:2,2:])**2+np.linalg.norm(scattered[2:,:2])**2
                formula=T*T+(1-T)**2-sign*2*T*(1-T)*overlap
                assert abs(coincidence-formula)<1e-13
                vals.setdefault(name,[]).append(coincidence)
    return {"neutral_LH_weak_singlet_components":["L_up H_down","-L_down H_up"],
            "balanced_catalyst_export_odd_and_old_joint_fidelity":saved,
            "beam_splitter_T_range":[.45,.55],"independent_internal_overlap_squared_range":[.8,1.],
            "conditional_one_per_output_probability":{
                key:[round(min(v),10),round(max(v),10)] for key,v in vals.items()},
            "example_50_coincidence_threshold_half_independent_one_sided_error":
                round(math.exp(-2*50*(.5-max(vals["boson"]))**2),10)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    audit=parser.parse_args().check
    output=json.dumps(check(),sort_keys=True,indent=2)+"\n"
    p=HERE/"independent_results.json"
    if audit:
        assert json.loads(p.read_bytes())==json.loads(output)
    else:
        p.write_bytes(output.encode())
    print(hashlib.sha256(output.encode()).hexdigest()[:12])
