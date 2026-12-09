"""Parity-resolved spectral enclosures for a finite massive shear frame."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True


def source():
    file=HERE/"../2942/independent_check.py"
    spec=importlib.util.spec_from_file_location("realspace_contact",file)
    oldmod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oldmod)
    material=json.loads((HERE/"../2935/inputs.json").read_bytes())
    _,h=oldmod.physical_contact(material,"hard")
    q,uq=np.linalg.eigh(h[1:,1:])
    b=uq.T@h[0,1:]
    n,l=50,15
    k=2*np.pi*np.arange(n)/n
    cx=np.cos(np.pi*l/n)*(np.cos(k-np.pi*l/n))[:,None,None]
    cy=np.cos(k)[None,:,None]
    cz=np.cos(k)[None,None,:]
    energy=-.4*(cx+cy+cz)
    emin=float(energy.min())
    low,high=.001,.2
    for _ in range(63):
        d=(low+high)/2
        x=emin-d
        f=1+np.sum(b*b/(x-q))*np.mean(1/(energy-x))
        if f<0:low=d
        else:high=d
    d=(low+high)/2
    e=emin-d
    chi=b/(e-q)
    openweight=(np.dot(b,chi)/(e-energy))**2/n**3
    norm=np.dot(chi,chi)+openweight.sum()
    cfree=float(.8*(np.cos(np.pi*l/n)*np.cos(np.pi/n)+1))
    copen=.8*(cx+cy)
    length_coeff=float(np.sum(openweight*copen)/norm)
    return d,cfree,length_coeff,float(chi@chi/norm)


def box_trial_upper(parity,mass,stiffness,A,size=24):
    # Real sine/cosine Dirichlet trial space, independent of a truncated Gaussian.
    j=np.arange(size)
    nu=j+(.5 if parity==0 else 1)
    def integral(indices):
        ans=np.full(indices.shape,1/3,dtype=float)
        nonzero=indices!=0
        q=indices[nonzero]
        ans[nonzero]=2*np.where(q%2==0,1.,-1.)/(math.pi*q)**2
        return ans
    ix=j[:,None]-j[None,:]
    add=j[:,None]+j[None,:]+1+parity
    y2=integral(ix)+(1 if parity==0 else -1)*integral(add)
    matrix=np.diag((math.pi*nu)**2/(2*mass*A*A))+.5*stiffness*A*A*y2
    _,columns=np.linalg.eigh(matrix)
    trial=columns[:,0]
    # A Rayleigh quotient remains an upper bound even for a poor eigenvector.
    return float(trial @ matrix @ trial / np.dot(trial,trial))+1e-13


def gap_bound(coef,cmax,g,free=False):
    m0,k0,A=8e9,2000.,.0025
    eta=.000022
    eps=.010+20*A**2
    mlo,mhi=m0*(1-1e-5),m0*(1+1e-5)
    klo,khi=k0*(1-1e-5),k0*(1+1e-5)
    if free:
        p_error=schur=0.
    else:
        p_error=2*cmax*eta/(g-eta)
        d=cmax+eps
        den=g-2*eta-d*A*A-.001
        assert den>0
        schur=d*d*A*A/den
    cb_lo=coef-eps-p_error-schur
    cb_hi=coef+eps+p_error
    eig=[]
    for parity in (0,1):
        lower=(.5+parity)*math.sqrt((klo+2*cb_lo)/mhi)
        upper=box_trial_upper(parity,mlo,khi+2*cb_hi,A)
        assert lower<upper<.001
        eig.append([lower,upper])
    return dict(exact_gap_bracket=[eig[1][0]-eig[0][1],eig[1][1]-eig[0][0]],
                scalar_shape_coeff=coef,schur_coefficient=schur,flat_projection_coefficient_error=p_error,
                conditional_eigen_brackets_above_own_true_flat_ground=eig)


def observed_ramsey(shift):
    # A new operational readout, conditional on independent pulse and clock capability.
    # Quantized spectrum widths have already been enclosed in shift.
    t=4.e6
    phase_bias=.04
    # Meter/timing calibration per line gives at most 2e-8 in a pair-minus-free comparison.
    phases=[(shift[0]-2e-8)*t-phase_bias,(shift[1]+2e-8)*t+phase_bias]
    assert min(phases)>-math.pi/2 and max(phases)<math.pi/2
    values=[(1+contrast*math.sin(x))/2 for x in phases for contrast in (.8,1.)]
    # All-launched preparation/readout plus joint finite-sample budget.
    sample=math.sqrt(math.log(4/.01)/(2*50000))
    return dict(phase_interval=phases,probability_envelope=[max(0.,min(values)-.012-sample),min(1.,max(values)+.012+sample)])


def calculate():
    binding,c_free,c_length,closed=source()
    cmax=.8*(1+math.cos(.3*math.pi))
    base=gap_bound(c_free,cmax,binding,True)
    results={"binding":binding,"closed_probability":closed,"free":base}
    for name,c,cm in [("length",c_length,cmax),("corner",c_length+6*closed,6.)]:
        row=gap_bound(c,cm,binding)
        low,high=row["exact_gap_bracket"]
        ref=base["exact_gap_bracket"]
        row["pair_minus_free_gap"]=[low-ref[1],high-ref[0]]
        row["ramsey_against_free"]=observed_ramsey(row["pair_minus_free_gap"])
        results[name]=row
    assert results["length"]["ramsey_against_free"]["probability_envelope"][1]<.5
    assert results["corner"]["ramsey_against_free"]["probability_envelope"][0]>.5
    return results


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else:
        assert math.isclose(a,b,abs_tol=2e-13,rel_tol=1e-11)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    opts=p.add_mutually_exclusive_group(required=True)
    opts.add_argument("--write",action="store_true")
    opts.add_argument("--check",action="store_true")
    args=p.parse_args()
    out=HERE/"independent_results.json"
    values=calculate()
    if args.write:
        out.write_text(json.dumps(values,indent=2,allow_nan=False)+"\n",encoding="utf8")
    else:
        compare(values,json.loads(out.read_bytes()))
        print("2951: odd/even spectral enclosure and finite Ramsey holdout verified")
