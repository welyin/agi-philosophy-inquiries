"""An energy-preserving finite switch tested by independent two-route matter overlap."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
I=np.eye(9,dtype=complex)
v=np.eye(3).reshape(-1)/np.sqrt(3)
P=np.outer(v,v)


def close(x,y):
    np.testing.assert_allclose(x,y,atol=1e-11,rtol=0)


def switch(transport, follow):
    q=transport @ P @ transport.conj().T
    u=np.zeros((27,27),dtype=complex)
    # Input/output Hilbert spaces use the same three height labels. Only the
    # extremal total-energy shells omit one of the two colour representations.
    for j in range(3):
        for ei,pi in enumerate((P,I-P)):
            total=j+ei
            motion=transport if follow or total in (0,3) else I
            for ef,qf in enumerate((q,I-q)):
                k=total-ef
                if 0<=k<=2:
                    u[9*k:9*k+9,9*j:9*j+9]+=qf @ motion @ pi
    h0=np.kron(np.diag(np.arange(3)),I)+np.kron(np.eye(3),I-P)
    h1=np.kron(np.diag(np.arange(3)),I)+np.kron(np.eye(3),I-q)
    close(u.conj().T@u,np.eye(27))
    close(h1@u,u@h0)
    return u


def run():
    rho=P/3+(I-P)/12
    data={}
    for name,r in {"same":np.eye(3),"central":np.exp(2j*np.pi/3)*np.eye(3),
                   "two_signs":np.diag([1,-1,-1]),"cyclic":np.roll(np.eye(3),1,axis=0)}.items():
        rotation=np.kron(np.eye(3),r)
        f=Fraction(float(abs(np.trace(r))**2/9)).limit_denominator()
        q=(1-f)/2
        trials=[]
        for follow in (False,True):
            u=switch(rotation,follow)
            final=u@np.kron(np.diag([0,1,0]),rho)@u.conj().T
            prob=np.trace(final.reshape(3,9,3,9),axis1=1,axis2=3).diagonal().real
            exp=[Fraction(),Fraction(1),Fraction()] if follow else [2*q/3,1-5*q/6,q/6]
            close(prob,[float(a) for a in exp])
            close(prob @ [.25,1.,4.],1)
            trials.append([str(a) for a in exp])
        data[name]={"swap_disagreement_control":str(q),"work_plus_zero_minus_sudden":trials[0],
                    "work_plus_zero_minus_follow":trials[1],"mean_work_over_gap_sudden":str(q/2)}
    return {"initial_singlet_probability":"1/3","boltzmann_factor_excited_over_ground_per_level":"1/4",
            "battery_levels":3,"energy_shell_dimensions":[1,9,9,8],"route_challenges":data}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    out=HERE/"independent_results.json"
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    if parser.parse_args().check:
        if out.read_bytes().replace(b"\r\n",b"\n")!=raw:
            raise SystemExit("stored results differ")
    else:
        out.write_bytes(raw)
    print("2058 finite work port and colour overlap verified",hashlib.sha256(raw).hexdigest()[:12])
