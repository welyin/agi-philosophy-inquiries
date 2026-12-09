"""Finite interval entropy inferred from the complete chiral stress and two-sided energy receipts."""
import argparse
import json
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial

HERE = Path(__file__).resolve().parent


def split(row):
    levels = [row]
    while len(levels[-1]) > 1:
        r = levels[-1]
        levels.append([(a+b)/2 for a,b in zip(r,r[1:])])
    return [r[0] for r in levels], [r[-1] for r in reversed(levels)]


def local_derivative_bounds():
    row = [Fraction(0)]*9
    row[4] = Fraction(256,70)
    result = []
    for order in range(5):
        cells = [row]
        for _ in range(6):
            cells = [child for parent in cells for child in split(parent)]
        result.append([float(max(map(abs,cell)))+1e-12 for cell in cells])
        row = [(len(row)-1)*(b-a) for a,b in zip(row,row[1:])]
    return np.array(result)


def propagate(values,h):
    pos,vel = 0.,1.
    for z in values:
        if abs(z) < 1e-15:
            pos += h*vel
            continue
        root = math.sqrt(abs(z))
        arg = h*root
        c,s = (math.cosh(arg),math.sinh(arg)) if z>0 else (math.cos(arg),math.sin(arg))
        pos,vel = c*pos+s/root*vel, z*s/root*pos+c*vel
    return pos


def propagate_envelope(values, bin_width):
    # The remainder after the cubic in z*h*h is below 1e-27 per entry.
    # Decimal arithmetic also protects the small difference at negative z.
    assert max(abs(values))*bin_width**2 < 1e-6
    with localcontext() as ctx:
        ctx.prec = 40
        h = Decimal.from_float(bin_width)
        pos, vel = Decimal(0), Decimal(1)
        for value in values:
            z = Decimal.from_float(float(value))
            t = z*h*h
            c = 1+t*(1+t*(1+t/30)/12)/2
            s = h*(1+t*(1+t*(1+t/42)/20)/6)
            pos, vel = c*pos+s*vel, z*s*pos+c*vel
        return float(pos)


def run(cfg):
    L,beta,e = cfg["L"],cfg["beta"],cfg["amplitude"]
    a = math.pi/beta
    N = cfg["bin_count"]
    h = L/N
    x = (np.arange(N)+.5)/N
    # Centering reduces cancellation of the polynomial derivatives near x=1.
    p = Polynomial([1,0,-4])**4
    stress = []
    mechanical = []
    for sign in (-1,1):
        q = 1+sign*e*p.deriv()(x-.5)
        qp = sign*e*p.deriv(2)(x-.5)/L
        qpp = sign*e*p.deriv(3)(x-.5)/L**2
        stress.append(a*a*q*q - .5*qpp/q+.75*(qp/q)**2)
        j = math.pi/(12*beta**2)
        mechanical.append(L*float(np.mean((1+1/q)*((qp/q)**2/(48*math.pi) + j*(q-1)**2))))
    V = (stress[0]+stress[1])/2
    b = local_derivative_bounds()
    qmax,qmin = 1+e*b[1], 1-e*b[1]
    assert np.min(qmin)>0
    d1,d2,d3 = (e*b[i+1]/L**i for i in (1,2,3))
    slope = 2*a*a*qmax*d1 + .5*d3/qmin + 2*d1*d2/qmin**2 + 1.5*(d1/qmin)**3
    # 64 exact polynomial cells align with all calorimeter bins.
    assert N%64==0
    envelope = 1.5*h*np.repeat(slope,N//64) + cfg["normalized_stress_bias"] + 1e-10
    lo,hi = V-envelope,V+envelope
    assert np.min(lo)>-(math.pi/L)**2
    assert np.max(hi)<3 and np.min(lo)<0
    y0 = math.sinh(a*L)/a
    C = sum(cfg["centers"])
    delta = lambda y: C/6*math.log(y/y0)
    lower = delta(propagate_envelope(lo,h)-1e-5)-cfg["relative_entropy_read_error_nats"]
    upper = delta(propagate_envelope(hi,h)+1e-5)+cfg["relative_entropy_read_error_nats"]
    assert lower>.15
    b2 = cfg["coast_squared_slopes"]
    arithmetic, inverse = np.mean(b2), np.mean([1/x for x in b2])
    rad = math.sqrt(arithmetic**2-arithmetic/inverse)
    recovered = [arithmetic-rad, arithmetic+rad]
    assert np.allclose(recovered,b2)
    def coast_gap(roots):
        return C/6*(math.log(math.sinh(a*math.sqrt(np.mean(roots))*L)/(a*math.sqrt(np.mean(roots))))
                     -np.mean([math.log(math.sinh(a*math.sqrt(r)*L)/(a*math.sqrt(r))) for r in roots]))
    err = cfg["coast_count_moment_error"]
    mlo,mhi = arithmetic-err,arithmetic+err
    alo,ahi = inverse-err,inverse+err
    # Small root = (m/A)/(m+sqrt(m*m-m/A)), avoiding cancellation.
    radlo = math.sqrt(mlo**2-mhi/alo)
    radhi = math.sqrt(mhi**2-mlo/ahi)
    boxes=[[mlo/(ahi*(mhi+radhi)),mhi/(alo*(mlo+radlo))],[mlo+radlo,mhi+radhi]]
    return {"coasting":{"right_and_left_scaled_flux":[arithmetic,inverse],"recovered_slopes_squared":recovered,
                        "squared_slope_bounds":boxes,"entropy_gap":coast_gap(b2),
                        "drive_power_both_mirrors":math.pi/(6*beta**2)*sum((math.sqrt(r)-1)**2/math.sqrt(r) for r in b2)},
            "driven":{"slope_lower_bound":float(min(qmin)),"stress_global_lipschitz_bound":float(max(slope)),
                      "minimum_lower_normalized_potential":float(min(lo)),"maximum_upper_normalized_potential":float(max(hi)),
                      "entropy_gap_nats":delta(propagate(V,h)),"finite_readout_gap_nats":[lower,upper],
                      "source_work_two_mirrors":sum(mechanical)}}


def check(reference, result):
    if isinstance(result,dict):
        return result.keys()==reference.keys() and all(check(reference[k],v) for k,v in result.items())
    if isinstance(result,list):
        return len(reference)==len(result) and all(check(x,y) for x,y in zip(reference,result))
    return math.isclose(reference,result,rel_tol=1e-9,abs_tol=3e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    options=parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--write",action="store_true")
    options.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=HERE/"results.json"
    values=run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.write:
        out.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
    else:
        assert check(json.loads(out.read_bytes()),values)
        print("2969 finite interval transfer, measured energy envelopes and source closure verified.")
