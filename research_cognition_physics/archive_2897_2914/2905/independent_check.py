"""Weak-write entropy via a matching Gaussian and a classical likelihood integral."""
import argparse
import json
import math
from decimal import Decimal as D, getcontext
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent.parent / "archive_2878_2896" / "2887"
getcontext().prec = 65
HALF = D("0.5")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def entropy(n):
    return (1+n)*(1+n).ln() - n*n.ln()


def gaussian_and_gap(n, b, c):
    nu = n+HALF
    variance_gain = (1-c*c)*b
    kappa = (1+1/n).ln()
    n_effective = (nu*nu+2*nu*variance_gain).sqrt()-HALF
    gaussian_entropy_gain = entropy(n_effective)-entropy(n)
    gaussian_relative = kappa*b-gaussian_entropy_gain
    t = 2*b/n
    v = 1+(1-c*c)*t
    weights = [(1+c)/2, (1-c)/2]
    shifts = [1-c, -1-c]
    mixture_integral = D(0)
    for i, a in enumerate(shifts):
        for j, d in enumerate(shifts):
            exponent = t*(-a*a-d*d+v*(a+d)**2/(2*v-1))/2
            mixture_integral += weights[i]*weights[j]*exponent.exp()
    ratio = v/(2*v-1).sqrt()*mixture_integral
    return gaussian_relative, max(D(0),ratio.ln())


def entropy_from_matrix(mat):
    eigen = np.linalg.eigvalsh(mat)
    assert np.min(eigen)>-1e-14
    positive = eigen[eigen>0]
    return -np.dot(positive,np.log(positive))


def coherent_mixture_quadrature(n, amplitude, c):
    """Numerical cross-check, not used to certify bounds."""
    x,w = np.polynomial.hermite.hermgauss(30)
    x_mesh,y_mesh = np.meshgrid(x,x,indexing="ij")
    z = math.sqrt(n)*(x_mesh+1j*y_mesh).ravel()
    weights = np.outer(w,w).ravel()/math.pi
    dim = 14
    def block(shift):
        zz=z+shift
        vectors=np.empty((dim,len(zz)),complex)
        vectors[0] = np.exp(-abs(zz)**2/2)
        for level in range(1,dim):
            vectors[level] = vectors[level-1]*zz/math.sqrt(level)
        return (vectors*weights)@vectors.conjugate().T
    m = (1+c)/2*block(amplitude)+(1-c)/2*block(-amplitude)
    return entropy_from_matrix(m) - ((1+n)*math.log1p(n)-n*math.log(n))


def calculate():
    old = read(OLD/"independent_results.json")
    g,h,u = map(lambda x:D(str(x)),old["G_H_U"])
    eg,eh,eu = [D(str(v)) for v in old["frequency_form_and_roundoff_bounds"][:3]]
    d0, ed = D("0.375"),D("1e-13")
    nu = (u*h).sqrt()/(2*g)
    n = nu-HALF
    nlo = ((u-eu)*(h-eh)).sqrt()/(2*(g+eg))-HALF
    nhi = ((u+eu)*(h+eh)).sqrt()/(2*(g-eg))-HALF
    b0 = nu*d0*d0/(4*h)
    blo = (nlo+HALF)*(d0-ed)**2/(4*(h+eh))
    bhi = (nhi+HALF)*(d0+ed)**2/(4*(h-eh))
    k = (1+1/n).ln()
    coef = (k/nu+1/(n*(1+n)))/2
    def row(a,c):
        a,c = D(str(a)),D(str(c))
        b = b0*a*a
        gl, _ = gaussian_and_gap(nhi, blo*a*a,c)
        gh,r = gaussian_and_gap(nlo, bhi*a*a,c)
        lo = max(D(0),gl-D("1e-50"))
        hi = min((1+1/nlo).ln()*bhi*a*a, gh+r+D("1e-50"))
        kl = (1+1/nhi).ln()*blo*a*a
        kh = (1+1/nlo).ln()*bhi*a*a
        # Exact entropy gain is nonnegative by concavity and bounded by log 2.
        slo,shi = max(D(0),kl-hi), min(D(2).ln(),kh-lo)
        if c*c==1:
            slo,shi=D(0),D(0)
        num = coherent_mixture_quadrature(float(n),float(b.sqrt()),float(c))
        assert float(slo)-2e-14<=num<=float(shi)+2e-14
        if c==1:
            assert abs(num)<5e-14
        return {"relative_interval":[float(lo),float(hi)],"entropy_gain_interval":[float(slo),float(shi)],
                "non_gaussian_gap_upper":float(r),"finite_Fock_entropy_estimate":float(num),
                "quadratic_modular":float(k*b),"leading_entropy":float(k*(1-c*c)*b)}
    rows = {f"{a}:{c}":row(a,c) for a in (.05,.025,.125,1.) for c in (0,.6,1)}
    base = rows["1.0:0"]["finite_Fock_entropy_estimate"]
    oldlo, oldhi = old["certified_mode_Holevo_interval"]
    assert oldlo<base<oldhi
    return {"thermal_occupation":float(n),"amplitude_squared_at_one":float(b0),
            "balanced_D_coefficient_per_b_squared":float(coef),
            "balanced_D_coefficient_per_a_fourth":float(coef*b0*b0),
            "occupation_endpoints":[float(nlo),float(nhi)],"rows":rows}


def equal(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            equal(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y):
            equal(a,b)
    else:
        assert math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-15), (x,y)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    current=calculate()
    if args.check:
        equal(current,read(HERE/"independent_results.json"))
        print("2905 independent entropy bounds, Fock integration and old regression passed")
    else:
        print(json.dumps(current,indent=2,allow_nan=False))
