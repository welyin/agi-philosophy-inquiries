"""McGuire trimer: compact three-body perturbations and equal-energy dressed ground states."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def gauss(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (1+x)/2, w/2


def original_form(q):
    def at(a,b):
        return 4/((2-1j*q*a)*(2-1j*q*b))
    return float((at(-2/3,-1/3)+at(1/3,-1/3)+at(1/3,2/3)).real/3)


def weak(radius,n):
    y, w = gauss(n)
    z = radius*y
    density = 4*z*np.exp(-2*z)*radius*w
    bump = (1-y)**2
    probability = float(density@bump)
    variance = float(density@(bump**2))-probability**2
    slope = 5*probability/6 - (5/9)*float(density@(z*z*bump))
    amplitude = .1
    shift = amplitude*probability
    lower = shift-amplitude**2*variance/(.75-shift)
    dW = -2*(1-y)/radius
    xi = .2
    return dict(radius=radius, energy_slope=probability, span_slope=slope,
                span_per_line_shift=slope/probability, h=amplitude,
                energy_shift_enclosure=[lower,shift],
                breakup_gap_enclosure=[.75-shift,.75-lower],
                kick_phase=xi, kick_work=xi**2*float(density@(dW*dW)),
                kick_change_I_rate=-2*xi*float(density@(z*dW)))


def dress(nu,n):
    # Ordered gaps (u z, (1-u) z). Only the compact change needs quadrature.
    u, wu = gauss(n)
    t, wt = gauss(n)
    u = u[:,None]
    it = 2*(1-u+u*u)/3
    z_limit = 1/np.sqrt(it)
    z = z_limit*t
    inertia = it*z*z
    density = (wu[:,None]*wt)*z_limit*4*z*np.exp(-2*z)
    b = (1-inertia)**3
    delta = (2*nu*b+(nu*b)**2)*density
    normalization = 1+np.sum(delta)
    def average(old, operator):
        return float((old+np.sum(delta*operator))/normalization)
    form = []
    for q in (.5,1.,2.,4.):
        op = (np.cos(q*z*(1+u)/3)+np.cos(q*z*(2*u-1)/3)+np.cos(q*z*(2-u)/3))/3
        f = average(original_form(q),op)
        form.append(dict(q=q, F=f, elastic_weight=9*f*f, recoil=q*q/6))
    return dict(nu=nu,norm_ratio=float(normalization), mean_span=average(1.,z),
                mean_square_radius=average(5/18,inertia/3), spectrum=form)


def local_equation_test(nu):
    # Independent second derivatives in the two physical ordered gaps.
    def shape(a,b):
        z = a+b
        inertia = 2*(a*a+a*b+b*b)/3
        return math.exp(-z)*(1+nu*max(1-inertia,0)**3)
    step = .0001
    residual = 0.
    for a,b in ((.12,.23),(.46,.35),(.8,.17),(.9,1.1)):
        z = a+b
        inertia = 2*(a*a+a*b+b*b)/3
        y = max(1-inertia,0)
        v = nu*(12*inertia*y-6*(1-z)*y*y)/(1+nu*y**3)
        psi = shape(a,b)
        lap = (shape(a+step,b)+shape(a-step,b)+shape(a,b+step)+shape(a,b-step)-4*psi)/step**2
        mixed = (shape(a+step,b+step)-shape(a+step,b-step)
                 -shape(a-step,b+step)+shape(a-step,b-step))/(4*step**2)
        residual = max(residual,abs(-lap+mixed+(v+1)*psi))
    assert residual<2e-6
    return residual


def calculate():
    weak_rows=[weak(r,64) for r in (1.,2.)]
    rows=[dress(nu,48) for nu in (0.,-.5,.6)]
    for s in rows:
        check=dress(s["nu"],72)
        assert abs(check["mean_span"]-s["mean_span"])<1e-13
        assert max(abs(a["F"]-b["F"]) for a,b in zip(s["spectrum"],check["spectrum"]))<1e-13
    assert weak_rows[0]["span_per_line_shift"]>weak_rows[1]["span_per_line_shift"]
    return dict(energy_unit="hbar^2 c^2/m", length_unit="1/c", trimer_energy=-1.,
                dimer_energy=-.25, weak_triples=weak_rows, equal_energy_triples=rows,
                finite_difference_residual=local_equation_test(.6))


def compare(a,b):
    if isinstance(a, dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=2e-8,abs_tol=2e-10),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    result=calculate()
    if parser.parse_args().check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3547 compact three-body force, equal-energy shapes, recoil weights verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
