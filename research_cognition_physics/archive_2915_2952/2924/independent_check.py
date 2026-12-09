"""Independent four-row volume test, including primitive neutral and ionic data."""
import argparse
import itertools
import json
import math
from decimal import Decimal as D, getcontext
from pathlib import Path


getcontext().prec=45
HERE=Path(__file__).resolve().parent
def ds(s):
    return tuple(D(t) for t in s.split())


ALPHA=ds("481090977315.9 478911878447.9 476867027166.9 475283963017.6 473774909821.9")
DA=ds("3.4 4.1 2.7 4.0 2.4")
GAMMA=ds("108197800720.0 112635960391.1 116785150892.3 119917471350.4 122893863395.6")
DG=ds("11.1 11.1 11.1 11.1 11.1")
MASS=ds(".976715921749 .988355799258 1 1.011649212140 1.023305557965")
DM=ds("4e-12 4e-12 0 4e-12 4e-12")
Y=ds("1358484476.2 2268486592.6 992714586.6 946921774.9")
DY=ds("2.2 1.9 2.1 2.9")


def consecutive(a):
    return [p-q for p,q in zip(a,a[1:])]


def neutral(a):
    return a[0],a[1]-a[2],a[2],a[3]


def params(x,m,row):
    den=x[0]*m[2]-x[2]*m[0]
    return (x[row]*m[2]-x[2]*m[row])/den,(x[0]*m[row]-x[row]*m[0])/den


def coeff(x,g,m):
    # Remove mass and 411 nm via rows 0,2, then eliminate the 467 nm residual in row 1.
    a,b=params(x,m,1)
    c,d=params(x,m,3)
    b1=g[1]-a*g[0]-b*g[2]
    b3=g[3]-c*g[0]-d*g[2]
    ratio=b3/b1
    return (ratio*a-c,-ratio,ratio*b-d,D(1)),b1,ratio


def mass_edge(a):
    return consecutive([1/t for t in a])


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def bits(p,dp,k):
    values=[(x-k*d,x+k*d) if d else (x,) for x,d in zip(p,dp)]
    return itertools.product(*values)


def comb(k):
    y=neutral(Y)
    low,high=D("Infinity"),D("-Infinity")
    least_b1,most_b1=D("Infinity"),D("-Infinity")
    # 2^14 independent choices in the five 411nm parents, five 467nm parents, four mass ratios.
    for mparents in bits(MASS,DM,k):
        m=mass_edge(mparents)
        for xparents in bits(ALPHA,DA,k):
            x=consecutive(xparents)
            stable_d=x[0]*m[2]-x[2]*m[0]
            assert stable_d>0
            a,b=params(x,m,1)
            c,d=params(x,m,3)
            for gparents in bits(GAMMA,DG,k):
                g=consecutive(gparents)
                b1=g[1]-a*g[0]-b*g[2]
                least_b1,most_b1=min(least_b1,b1),max(most_b1,b1)
                assert b1<0
                rho=(g[3]-c*g[0]-d*g[2])/b1
                l=(rho*a-c,-rho,rho*b-d,D(1))
                center=dot(l,y)
                raw_y=(l[0], l[1], l[2]-l[1], l[3])
                span=k*sum(abs(v)*e for v,e in zip(raw_y,DY))
                low,high=min(low,center-span),max(high,center+span)
    return dict(residual_Hz=[float(low),float(high)],training_gamma_residual_Hz=[float(least_b1),float(most_b1)])


def make():
    x=consecutive(ALPHA)
    g=consecutive(GAMMA)
    m=mass_edge(MASS)
    y=neutral(Y)
    l,b1,rho=coeff(x,g,m)
    assert max(abs(dot(l,v)) for v in (x,g,m)) < D("1e-31")
    d=dot(l,y)
    facts=dict(prediction_Hz=float(y[-1]-d), neutral_observed_Hz=float(y[-1]),
               residual_Hz=float(d), weights_adjacent=list(map(float,l)),
               weights_neutral_direct=list(map(float,(l[0],l[1],l[2]-l[1],l[3]))),
               calibration_gamma_residual_Hz=float(b1), amplification=float(rho))
    # Contrast to reusing the weaker, two-direction model from 2923.
    a,b=params(x,m,3)
    facts["neutral_two_direction_residual_Hz"]=float(y[3]-a*y[0]-b*y[2])
    assert D(3900)<d<D(4010)
    checks={str(k):comb(k) for k in (1,3,5)}
    assert checks["5"]["residual_Hz"][0]>0
    direct_cov=-(float(DY[2])**2)
    return dict(central=facts,finite_boxes_Hz=checks,
                derived_neutral_middle_edge_Hz=float(y[1]),
                neutral_adjacent_170_and_172_cov_Hz2_if_independent_direct=direct_cov,
                mass_and_optics="Door 2025 Table I + supplement VIII; neutral Ono final Table II, separate laboratories")


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return math.isclose(a,b,rel_tol=5e-15,abs_tol=3e-8)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--check",action="store_true")
    opts=p.parse_args()
    z=make()
    out=HERE/"independent_results.json"
    if opts.check:
        assert same(z,json.loads(out.read_text(encoding="utf8")))
        print("PASS: fourth neutral edge conditional change, all shared parents and exact box extrema")
    else:
        out.write_text(json.dumps(z,indent=2,allow_nan=False)+"\n",encoding="utf8")
