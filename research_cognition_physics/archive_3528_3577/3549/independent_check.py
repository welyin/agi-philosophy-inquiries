"""Moving B2 wrapping correction, residue test and exact nonrelativistic ring limit."""
import argparse
import cmath
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAPIDITY = .8


def phase(theta,alpha):
    s=cmath.sinh(theta)
    return alpha*s*(s*s-math.sinh(RAPIDITY)**2)**2


def delta_derivative(theta,alpha):
    s=math.sinh(theta)
    y=math.sinh(RAPIDITY)**2
    return alpha*math.cosh(theta)*(s*s-y)*(5*s*s-y)


def bisect(f,lo,hi):
    assert f(lo)*f(hi)<=0
    positive_lo = f(lo)>0
    for _ in range(80):
        mid=(lo+hi)/2
        if (f(mid)>0)==positive_lo:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def single(x,length,j,alpha):
    # Cross-multiplied equation stays regular at the fusion pole.
    p=2*math.pi*j/length
    m2=2*math.cos(x)
    mu=math.sin(x)
    s=math.sin(2*x)
    sign=(-1)**j
    residue=2*math.tan(2*x)*math.exp(-phase(2j*x,alpha).imag)
    def ch(u):
        return math.hypot(1,p/(2*math.cos(u)))
    def equation(u):
        sina=math.sin(2*u)
        return (sina-s)-sign*(sina+s)*math.exp(-length*ch(u)*math.sin(u)
                                              -phase(2j*u,alpha).imag)
    u=bisect(equation, .75*x,1.25*x)
    pole_shift=(u-x)
    e0=math.hypot(p,m2)
    # Rationalized E(u)-E(x) avoids cancellation in a weak binding limit.
    shift=-4*math.sin(u+x)*math.sin(u-x)/(math.hypot(p,2*math.cos(u))+e0)
    asymptotic=-sign*mu*residue*math.exp(-mu*length*ch(x))/ch(x)
    return dict(length=length,momentum_integer=j,p=p,complex_root_shift=pole_shift,
                leading_energy_shift=asymptotic, resummed_constituent_shift=shift,
                relative_difference=shift/asymptotic-1)


def nr(length,kappa,j):
    sign=(-1)**j
    def f(w):
        e=sign*math.exp(-w*length)
        return w*(1-e)-kappa*(1+e)
    root=bisect(f,.75*kappa,1.25*kappa)
    return -(root-kappa)*(root+kappa)


def compute():
    x=.2
    rows=[]
    for alpha in (0.,.7):
        at_pole=math.exp(-phase(2j*x,alpha).imag)
        assert abs(phase(RAPIDITY,alpha))<1e-16 and abs(delta_derivative(RAPIDITY,alpha))<1e-16
        for z in (.31+.2j,.7+.1j):
            assert abs(phase(1j*math.pi-z,alpha)-phase(z,alpha))<2e-14
            assert abs(phase(-z,alpha)+phase(z,alpha))<1e-14
        # Numeric residue check (imaginary rapidity approaching the same pole).
        eps=1e-7
        h=2j*x+eps
        s=math.sin(2*x)
        smat=(cmath.sinh(h)+1j*s)/(cmath.sinh(h)-1j*s)*cmath.exp(1j*phase(h,alpha))
        residue=2*math.tan(2*x)*at_pole
        assert abs((eps*smat/1j).real-residue)<2e-12
        levels=[single(x,l,j,alpha) for l in (28.,40.,56.) for j in (0,1)]
        even,odd=levels[2],levels[3]
        m2=2*math.cos(x)
        d0,d1=even["resummed_constituent_shift"],odd["resummed_constituent_shift"]
        # E1(L)^2-P1^2-E0(L)^2, cancelling the common rest mass without a subtraction fit.
        invariant_difference=d1*(2*math.hypot(odd["p"],m2)+d1)-d0*(2*m2+d0)
        rows.append(dict(alpha=alpha, pole_residue=residue, invariant_contrast_L40=invariant_difference,
                         pole_residue_relative=at_pole, levels=levels))
    comparisons=[]
    for xnr in (.15,.075,.0375):
        extent=7.
        length=extent/math.sin(xnr)
        for j in (0,1):
            relativistic=single(xnr,length,j,0.)["resummed_constituent_shift"]
            exact=nr(length,math.sin(xnr),j)
            comparisons.append(dict(x=xnr,mu_L=extent,momentum_integer=j,
                                    NR_exact_shift=exact,relative_QFT_constituent_difference=relativistic/exact-1))
    return dict(x=x,theta_match=RAPIDITY,m1=1.,m2=2*math.cos(x),
                m3=math.sin(3*x)/math.sin(x),mu=math.sin(x),
                signed_parity_contrast_L40=[a["levels"][3]["resummed_constituent_shift"]-
                                             a["levels"][2]["resummed_constituent_shift"] for a in rows],
                variants=rows,NR_check=comparisons)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=3e-8,abs_tol=1e-12),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    result=compute()
    if parser.parse_args().check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3549 single moving bound state, residue, parity and exact Galilean ring checks passed")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
