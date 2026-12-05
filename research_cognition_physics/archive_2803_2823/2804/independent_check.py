"""Check the source quadratic form by independent Gaussian quadrature."""
import argparse
import json
import math
from fractions import Fraction as F
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def chi_square_rule(dimension, n=7):
    alpha=dimension/2-1
    j=np.arange(n,dtype=float)
    diag=2*j+1+alpha
    off=np.sqrt(j[1:]*(j[1:]+alpha))
    nodes,vec=np.linalg.eigh(np.diag(diag)+np.diag(off,1)+np.diag(off,-1))
    return 2*nodes,vec[0]**2


def run():
    # Resolve the second four-vector into components along and perpendicular
    # to the first. These three independent ingredients generate the full Gram matrix.
    a,w_a=chi_square_rule(4)
    v,w_v=chi_square_rule(3)
    z,w_z=np.polynomial.hermite.hermgauss(8)
    A=a[:,None,None]
    para=np.sqrt(2)*z[None,None,:]
    C=np.sqrt(A)*para
    B=para**2+v[None,:,None]
    D=(A*B-C**2)/4
    weight=w_a[:,None,None]*w_v[None,:,None]*w_z[None,None,:]/math.sqrt(math.pi)
    exp=lambda x: float(np.sum(weight*x))
    np.testing.assert_allclose([exp(C*C),exp(D),exp(D*D)],[4,3,22.5],atol=1e-12)
    scale=0.5
    rows=[]
    for c in (0.,0.25):
        mus=[]
        for t in [0.,scale,2*scale]:
            # <L^2> obtained from the norm of L psi; no application of L^2.
            coord=2*t*t*exp(A+B-2*C)
            grup=t*t*exp(D)
            grup_squared=exp(abs(.75j*t*C+t*t*D)**2)
            mus.append(14.125+(.25*coord+.5*grup+c*grup_squared)/2)
        contrast=mus[2]-4*mus[1]+3*mus[0]
        assert abs(contrast-6*c*22.5*scale**4)<3e-13
        rows.append(dict(c=c,mu=mus,W=contrast))
    # Reconstruct the moment rather than integrating the spectral sine
    # with an artificial cutoff.
    coeff=[F(17,4),F(425,128),F(95,256),F(5,256),F(1,1024)]
    moment=lambda m: math.prod(10+2*j for j in range(m))
    upper=sum(x*y*moment(i+j) for i,x in enumerate(coeff) for j,y in enumerate(coeff))
    assert upper==F(97652677,2048)
    h=2**(-25)*float(upper)+2e-10*2**24
    pcdf=lambda t,s: (1-1.5j*t)**(-2)*(1-.5j*t*s)**(-2)
    p=.2480507469686566
    incorrect_gap=(1-2*p)*abs((pcdf(.5,1)-pcdf(.5,2)).imag)/2
    assert incorrect_gap>.0453 and rows[1]["W"]-16*h>2.03
    return dict(positive_form_gaussian_trials=rows,chi_square_spectral_bound=float(upper),
                W_halfwidth=8*h,wrong_potential_first_ticket_gap=incorrect_gap)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    obj=run();path=HERE/"independent_results.json"
    if args.write:path.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8")
    if args.check:assert obj==json.loads(path.read_text(encoding="utf-8"))
    print("2804 independent positive-form quadrature",obj["W_halfwidth"])
