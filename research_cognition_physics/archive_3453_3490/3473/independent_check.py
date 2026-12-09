"""Two distinct gaps with a finite energy-exchanging reservoir, plus a coherent control."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
STATES=np.array(list(itertools.product((0,1),repeat=2)),dtype=float)
LEVELS=STATES*np.array([1.,2.])


def logsum(x):
    top=np.max(x)
    return float(top+np.log(np.exp(x-top).sum()))


def volume(e, x, c, slopes):
    states=LEVELS@(1+x*np.array(slopes[:2]))
    rate=1+x*slopes[2]
    return logsum(c*np.log(np.maximum(e-states,1e-250)/rate))


def ensemble(e,c):
    energy=LEVELS.sum(axis=1)
    rem=e-energy
    a=(c-1)*np.log(rem)
    p=np.exp(a-logsum(a))
    temp=(p@rem)/c
    return temp,rem,p


def bisect(f, target, lo, hi):
    assert f(lo)<=target<=f(hi)
    for _ in range(90):
        mid=(lo+hi)/2
        if f(mid)<target:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def finite(c,slopes,temp=2.):
    e=bisect(lambda v:ensemble(v,c)[0],temp,3.000001,4.+3*c)
    _,rem,p=ensemble(e,c)
    reduced=LEVELS@(np.array(slopes[:2])-slopes[2])
    delta=reduced-p@reduced
    curvature=-(c-1)*float(p@(delta*delta/rem))
    log_rate=-(c-1)*delta/rem
    dp=p*(log_rate-p@log_rate)
    heat=dp@LEVELS
    energy_prime=float(p@(LEVELS@np.array(slopes[:2])+slopes[2]*rem))
    reservoir_heat=energy_prime-float(p@(LEVELS@np.array(slopes[:2]))+heat.sum()+slopes[2]*(p@rem))
    assert abs(sum(heat)+reservoir_heat)<1e-12
    entropy=volume(e,0,c,slopes)
    def at(x):
        return bisect(lambda v:volume(v,x,c,slopes),entropy,.9*e,1.1*e)
    step=.003
    measured=(at(step)+at(-step)-2*e)/step**2
    assert abs(measured-curvature)<1.5e-6
    capacities=np.array([v*v/(4*temp**2*np.cosh(v/(2*temp))**2) for v in (1.,2.)]+[float(c)])
    slopes=np.array(slopes)
    shift=slopes-(capacities@slopes)/sum(capacities)
    canon=-temp*float(capacities@(shift*shift))
    return dict(modes=c,slopes=slopes.tolist(),E=e,temperature=temp,work_slope=energy_prime,
                reversible_curvature=curvature,finite_step_curvature=measured,
                canonical_entropy_projection=canon,heat_slopes=[*heat,reservoir_heat])


def coherent(t=2.,j=.2):
    bare=np.array([0.,2.,1.,3.])
    h0=np.diag(bare)
    h0[1,2]=h0[2,1]=j
    g=np.diag(LEVELS@np.array([1.,-1.]))
    e,v=np.linalg.eigh(h0)
    p=np.exp(-e/t)
    p/=p.sum()
    verts=v.T@g@v
    slopes=np.diag(verts)
    curve=sum(2*(p[a]-p[b])*abs(verts[a,b])**2/(e[a]-e[b])
              for a in range(4) for b in range(a+1,4))
    residual=slopes-p@slopes
    centered=e-p@e
    residual-=centered*(p@(residual*centered))/(p@(centered**2))
    entropy_curve=curve-(p@(residual**2))/t
    return dict(levels=e.tolist(),fixed_adiabatic_occupations_curvature=curve,
                reequilibrating_fixed_entropy_curvature=entropy_curve,
                zero_exchange_frozen_curvature=0.,exchange_line=e[2]-e[1],
                exchange_line_source_amplitude=abs(verts[1,2]))


def calc():
    rows=[finite(c,[1.,-1.,0.]) for c in (4,12,64)]
    for slopes in ([1.,1.,0.],[1.,1.,1.]):
        rows.append(finite(4,slopes))
    return dict(finite_reservoir=rows,coherent_isolated_pair=coherent())


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-7,rel_tol=2e-8)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    check=p.parse_args().check
    r=calc()
    dest=HERE/"independent_results.json"
    if check:
        assert close(r,json.loads(dest.read_text(encoding="utf8")))
    else:
        dest.write_text(json.dumps(r,indent=2)+"\n",encoding="utf8")
    print("3473 independent OK")
