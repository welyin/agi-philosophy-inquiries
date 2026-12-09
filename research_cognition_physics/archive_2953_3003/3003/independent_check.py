"""Differential/common clamps and a three-spin chiral rival, retaining the old fourth spin."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
I=np.eye(16,dtype=complex)
LAMBDA=.1


def swap(i,j):
    v=np.arange(16)
    a,b=3-i,3-j
    flip=((v>>a)^(v>>b))&1
    return I[v^(flip<<a)^(flip<<b)]


PAW,PAB,PWB=swap(0,1),swap(0,2),swap(1,2)
XW=PAW/2-I/4
XB=PAB/2-I/4
BASE=XW+XB
DIFF=XW-XB
Y=1j*(XW@XB-XB@XW)
S_AW=(I-PAW)/2
S_BR=(I-swap(2,3))/2
S_WR=(I-swap(1,3))/2
RHO=((5/6)*S_AW+(1/18)*(I-S_AW))@S_BR
assert np.isclose(np.trace(RHO),1)


def evolved(h,time):
    en,v=np.linalg.eigh(h)
    return (v*np.exp(-1j*time*en))@v.conj().T


def integrate(h,op,time):
    en,v=np.linalg.eigh(h)
    gap=en[:,None]-en[None,:]
    kernel=time*np.exp(.5j*gap*time)*np.sinc(gap*time/(2*np.pi))
    return v@((v.conj().T@op@v)*kernel)@v.conj().T


def evaluate():
    cases={}
    for drive in (False,True):
        h=BASE-(PWB/16 if drive else 0)
        omega=9/8 if drive else 1.
        assert np.linalg.norm(1j*(h@DIFF-DIFF@h)+2*omega*Y)<1e-14
        for coeff in (4/3,2.,4.,8.):
            time=coeff*np.pi
            w=evolved(h,time)
            rho=w@RHO@w.conj().T
            expected=lambda op:float(np.trace(op@rho).real)
            dval=-7*np.cos(omega*time)/12
            assert abs(expected(DIFF)-dval)<2e-13
            rows={}
            for name,k,eta in [("common",LAMBDA*BASE,0),("opposed",LAMBDA*DIFF,0),
                               ("opposed_chiral",LAMBDA*DIFF+.2*Y,.2)]:
                impulse=float(np.trace(integrate(h,-k,time)@RHO).real)
                predicted=7*LAMBDA*time/12 if name=="common" else (
                    7*LAMBDA*np.sin(omega*time)/(12*omega)+eta*(dval+7/12)/(2*omega))
                assert abs(impulse-predicted)<2e-13
                pointers={}
                for half in (.01,.04):
                    up,down=evolved(h+half*k,time),evolved(h-half*k,time)
                    z=np.trace(up@RHO@down.conj().T)
                    val=z.imag/(2*half)
                    bound=(2*time*np.linalg.norm(k,2))**3*half**2/12
                    assert abs(val-impulse)<bound+2e-13
                    pointers[str(half)]={"raw_X":float(z.real),"raw_Y":float(z.imag),
                        "mean_secant":float(val),"rigorous_secant_error_bound":float(bound)}
                rows[name]={"end_force":expected(-k),"mean_impulse":impulse,"pointers":pointers}
            cases[f"{'pulse' if drive else 'idle'}_{coeff:.10g}pi"]={
                "AW_AB_energies":[expected(XW),expected(XB)],
                "BR_WR_singlet_probabilities":[expected(S_BR),expected(S_WR)],
                "pulse_off_switch_work":expected(PWB/16) if drive else 0,"clamps":rows}
    return cases


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,atol=1e-11,rtol=1e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args=parser.parse_args()
    values=evaluate()
    path=HERE/"independent_results.json"
    if args.write:
        with path.open("x",encoding="utf-8") as fp:
            json.dump(values,fp,allow_nan=False,indent=2)
            fp.write("\n")
    else:
        compare(values,json.loads(path.read_text(encoding="utf-8")))
        print("3003 independent: four-spin partner, instantaneous/cumulative force, clamp and chiral rival passed")
