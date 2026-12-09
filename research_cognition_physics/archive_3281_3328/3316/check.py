"""Free shear at finite wavenumber and the matched two-derivative interacting saddle."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE=Path(__file__).resolve().parent


def compute(cfg,order):
    x,w=np.polynomial.legendre.leggauss(order)
    rows=[]
    fourpi=(4*math.pi)**-2
    for tau in cfg["proper_times"]:
        log_range=math.log(54/tau)
        s=tau*np.exp((1+x)*log_range/2)
        wt=w*log_range*s*np.exp(-s)/2
        T=fourpi*np.sum(wt/s**2)
        TR=fourpi*np.sum(wt/s)/6
        a=s[:,None]; b=s[None,:]
        J=fourpi*np.sum(wt[:,None]*wt[None,:]*np.exp(a*b/(a+b))/(a+b)**2)
        a=s[:,None,None]; b=s[None,:,None]; c=s[None,None,:]
        t=1/(1/a+1/b+1/c)
        IR=fourpi**2*np.sum(wt[:,None,None]*wt[None,:,None]*wt[None,None,:]*
                            (a+b+c+t)/(6*(a*b+a*c+b*c)**2))
        interaction_R=6*J*TR-2*IR
        finite=[]
        for k in cfg["wavenumbers"]:
            y=(1-x**2)/4
            shear=fourpi*(wt/s**3) @ (-np.expm1(-np.outer(s,y)*k*k) @ (w/2))
            relative=shear/(T*k*k/6)
            maximum_deficit=k*k/10*6*TR/T
            assert 0<=1-relative<=maximum_deficit
            finite.append({"k":k,"free_hessian_over_leading":relative,
                           "analytic_upper_bound_on_relative_deficit":maximum_deficit})
        cases=[]
        for N,lam2 in cfg["species_and_squared_coupling"]:
            c0=-N*T/12
            cr=c0+lam2*interaction_R
            planck=-2*cr
            cases.append({"N":N,"lambda_squared":lam2,"free_R":c0,
                          "interaction_shift_R":lam2*interaction_R,"reduced_Planck_squared":planck,
                          "effective_G":1/(8*math.pi*planck)})
        rows.append({"tau":tau,"matched_tadpole":T,"interaction_R_per_lambda_squared":interaction_R,
                     "saddles":cases,"free_shear_shape":finite})
    return rows


def close(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-9,abs_tol=1e-14)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    result=compute(cfg,64)
    assert close(result,compute(cfg,46))
    path=HERE/"results.json"
    if p.parse_args().check:
        assert close(result,json.loads(path.read_bytes()))
        subprocess.run([sys.executable,"-B",str(HERE/"window_check.py"),"--check"],check=True)
        print("3316 induced shear, interacting kinetic coefficient and common window verified")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
