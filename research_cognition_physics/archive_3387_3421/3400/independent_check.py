"""Qubit flavor swaps, number-resolved readout and exact two-design Gaussian moments."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))


def ramsey(states):
    n=len(states[0])
    psi=np.kron(np.kron(states[0],states[1]),states[2]).reshape((n,n,n))
    # C=P12 P01 and C*=P01 P12. Both paths use two full SWAP pulses.
    forward=psi.swapaxes(0,1).swapaxes(1,2).ravel()
    reverse=psi.swapaxes(1,2).swapaxes(0,1).ravel()
    joint=np.vstack((forward,reverse))/math.sqrt(2)
    read=2*np.vdot(joint[0],joint[1]).imag
    bargmann=np.prod([np.vdot(states[i],states[(i+1)%3]) for i in range(3)])
    assert abs(read-bargmann.imag)<2e-15
    return float(read)


def calculate():
    lam=CFG["damping"]
    rt=math.sqrt(.5)
    states=np.array([[1,0],[0,1],[rt,rt],[rt,-rt],[rt,1j*rt],[rt,-1j*rt]],complex)
    t=np.array([ramsey([states[i] for i in item]) for item in itertools.product(range(6),repeat=3)])
    gram=abs(states.conj()@states.T)**2
    transfer=np.kron(np.kron(gram,gram),gram)
    assert np.max(abs(transfer@t-t))<2e-15
    assert abs(t@t-3)<3e-14
    rows=[]
    for steps in (1,2):
        # Each site has two radial powers in the leading contraction. For
        # Gamma(shape=2), E[u^2]=6 cancels the six-ray averaging denominator.
        transported=np.linalg.matrix_power(transfer,steps)@t
        coeff=float(-(t@transported)/(1+lam)**12)
        assert abs(coeff+3/(1+lam)**12)<1e-14
        rows.append({"column_length":steps,"power_of_kappa":4+6*steps,"coefficient":coeff,
                     "leading_at_kappa_0p124":coeff*.124**(4+6*steps)})
    h=.01
    nu=2*abs(h)/lam**3
    instructions=[]
    for sign in (-1,1):
        s=[states[0],states[2],states[4] if sign==1 else states[5]]
        signed=ramsey(s)
        r2=[1.,1.,1.]
        J=signed*math.exp(-lam*sum(r2))*math.prod(r2)
        herald=math.prod(lam*u*math.exp(-lam*u) for u in r2)
        p=(1+herald*signed)/2
        # Direct Poisson count sum verifies the finite exponential filter.
        exact_prob=math.exp(-nu/2+h*J)
        direct=sum(math.exp(-nu)*nu**k/math.factorial(k)*p**k for k in range(35))
        assert abs(exact_prob-direct)<1e-14
        instructions.append({"conjugation_sign":sign,"pair_fidelities":[float(abs(np.vdot(s[i],s[(i+1)%3]))**2) for i in range(3)],
                             "ramsey_sigma_y":signed,"number_herald_probability":herald,
                             "unconditional_signed_event":herald*signed,"J":J,"poisson_source_acceptance":direct})
    return {"flavors":2,"lambda":lam,"gaussian_chirality_second_moment":float(t@t),
            "absolute_source_sharp_bound":math.exp(-3)/(4*lam**3),"weak_transfer":rows,
            "finite_log_source_h":h,"mean_repetitions_for_filter":nu,"readout_examples":instructions}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-26),(a,b)


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--check",action="store_true")
    check=args.parse_args().check
    data=calculate()
    path=HERE/"independent_results.json"
    if check:
        compare(data,json.loads(path.read_text(encoding="utf8")))
        print("3400 coherent exchange-order readout, Poisson loading and finite Gaussian moments verified")
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
