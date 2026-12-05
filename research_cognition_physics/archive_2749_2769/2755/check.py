"""A coherent hard scatterer with a common one-quantum detector and energy donor."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def response(p,m,g,z):
    E=np.sqrt(m*m+p @ p)
    e=np.array([1,1j,0])/np.sqrt(2)
    value=0j
    for xyz,charge in zip((p,-p),g):
        pk=E-xyz[2]
        value+=charge*(-xyz @ e+z*pk)**2/pk
    return value


def rotate(c,t):
    mod=abs(c)
    if mod==0:
        return np.eye(2)
    a=np.cos(t*mod)
    b=c/mod*np.sin(t*mod)
    return np.array([[a,-b.conjugate()],[b,a]])


def conditional_rotations(diagonals,t):
    return np.block([[rotate(diagonals[i],t) if j==i else np.zeros((2,2))
                      for j in range(len(diagonals))] for i in range(len(diagonals))])


def click(L,rho,accept):
    return float(np.trace(accept @ L @ rho @ L.conj().T).real)


def run():
    data=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    U=np.array([[1,1],[1,-1]])/np.sqrt(2)
    plus=np.full((2,2),.5)
    mixed=np.eye(2)/2
    p=data["hard_momentum"]
    vals=[]
    for z in data["boost_step"]*np.arange(-2,3):
        coeff=np.array([response(np.array(axis)*p,data["hard_mass"],data["charges"],z)
                        for axis in ((1.,0.,0.),(0.,1.,0.))])
        D=np.diag(coeff)
        linear=D @ U-U @ D
        good=click(linear,mixed,np.eye(2))
        post=click(linear,plus,plus)
        assert abs(post)<1e-12
        worst=2*max(abs(coeff))
        errors=[]
        for lam in data["pulse_scales"]:
            full=conditional_rotations(coeff,lam) @ np.kron(U,np.eye(2)) @ conditional_rotations(coeff,-lam)
            assert np.allclose(full.conj().T @ full,np.eye(4))
            exact=full[1::2,0::2]/lam
            err=np.linalg.norm(exact-linear,2)
            bound=(np.sinh(lam*worst)-lam*worst)/lam
            assert err<=bound+1e-12
            errors.append(round(float(err),10))
        # A surviving record of the emission stage removes the interference.
        tagged=click(D@U,mixed,np.eye(2))+click(U@D,mixed,np.eye(2))
        vals.append({"z":round(float(z),8),"all_hard_results":round(good,9),
                     "postselected_leading":round(max(0.,post),9),
                     "stage_tag_distinguishable":round(tagged,9),"amplitude_errors":errors})
    assert np.ptp([r["all_hard_results"] for r in vals])>.001
    return {"round":2755,"conditioned_hard_denominator":round(click(U,plus,plus),9),"rates":vals}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=(json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    target=HERE/"results.json"
    if args.check:
        assert target.read_bytes()==result
    else:
        target.write_bytes(result)
    print("2755 main",hashlib.sha256(result).hexdigest()[:12])
