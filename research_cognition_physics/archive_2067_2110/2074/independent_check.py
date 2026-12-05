"""Finite-time interference of a physical singlet Hamiltonian along a projective loop."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def unitary(matrix, time):
    vals, vecs=np.linalg.eigh(matrix)
    return (vecs*np.exp(-1j*time*vals))@vecs.conj().T


def actual(ratio, sign):
    # omega=1, hbar=1; the run lasts 2pi/3 in these units.
    period=2*math.pi/3
    phi=np.eye(3).reshape(9)/math.sqrt(3)
    p=np.outer(phi,phi)
    q=np.eye(9)-p
    generator=np.kron(np.diag([1.,1.,-2.]),np.eye(3))
    mover=unitary(-sign*generator,period)
    rotating=unitary(-ratio*p+sign*generator,period)
    physical=mover@rotating
    idle=unitary(-ratio*p,period)
    relative=idle.conj().T@physical
    amplitude=phi@relative@phi
    thermal=np.trace((5*p/21+(16/21)*q/8)@relative)
    assert abs(thermal-(5*amplitude/21+2*(7+amplitude.conjugate())/21))<2e-12
    assert abs(thermal.imag-amplitude.imag/7)<2e-12
    nu=math.sqrt((ratio-sign)**2+8)
    v=nu*period/2
    analytic=(np.exp(1j*sign*period-1j*(ratio-sign)*period/2)*
              (math.cos(v)+1j*(ratio-sign)*math.sin(v)/nu))
    assert abs(amplitude-analytic)<2e-12
    leak=8*math.sin(v)**2/nu**2
    assert abs(1-abs(amplitude)**2-leak)<2e-12
    if ratio>1:
        bound=2*period/(ratio-1)+4/(ratio-1)**2
        assert abs(amplitude-np.exp(1j*sign*period))<=bound
    return [round(float(a),12) for a in (1-leak,amplitude.real,amplitude.imag,
                                            (1+thermal.imag)/2)]


def calculate():
    rows={str(r):{str(s):actual(r,s) for s in [-1,1]} for r in [2,10,80]}
    p,real,imag,_=rows["2"]["1"]
    assert p==1 and abs(real+.5)<1e-12 and abs(imag+math.sqrt(3)/2)<1e-12
    return {"columns":["ground_return","coherence_real","coherence_imag",
                       "unsorted_thermal_plus_y_probability"],"readings":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    path=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert json.loads(path.read_bytes())==result
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
