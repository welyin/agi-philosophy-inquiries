"""Verify two stress channels by an interval lower bound and independent RK4."""
import argparse
import json
import math
from decimal import Decimal as D, getcontext
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
getcontext().prec = 56
PAD = D("1e-42")


def pt(x):
    return D(x), D(x)


def outward(lo, hi):
    return lo-PAD, hi+PAD


def add(x, y):
    return outward(x[0]+y[0], x[1]+y[1])


def times(x, y):
    products = [a*b for a in x for b in y]
    return outward(min(products), max(products))


def inv(x):
    assert x[0] > 0
    return outward(1/x[1], 1/x[0])


def sqrt(x):
    return outward(x[0].sqrt(), x[1].sqrt())


def sinhh(x):
    return outward((x[0].exp()-(-x[0]).exp())/2, (x[1].exp()-(-x[1]).exp())/2)


def coth(x):
    z, w = (2*x[1]).exp(), (2*x[0]).exp()
    return outward((z+1)/(z-1), (w+1)/(w-1))


def pi_bracket():
    # Alternating Machin series; the true value lies between consecutive sums.
    def atan(q):
        s=sum((Fraction((-1)**j,(2*j+1)*q**(2*j+1)) for j in range(40)),Fraction())
        return s,s+Fraction(1,81*q**81)
    a,b=atan(5),atan(239)
    l,h=16*a[0]-4*b[1],16*a[1]-4*b[0]
    return outward(D(l.numerator)/D(l.denominator),D(h.numerator)/D(h.denominator))


def clock_boxes(u, scale, signed_amp):
    x=times(u,pt(".25"))
    # d/dx of the quartic in b, b=4x(1-x).
    b=times(pt(4),times(x,add(pt(1),times(pt(-1),x))))
    bp=add(pt(4),times(pt(-8),x))
    b2=times(b,b)
    b3=times(b2,b)
    f=times(b3,b)
    fp=times(pt(4),times(b3,bp))
    fpp=add(times(pt(12),times(b2,times(bp,bp))),times(pt(-32),b3))
    p=add(u,times(pt(4*signed_amp),f))
    q=add(pt(1),times(pt(signed_amp),fp))
    qp=times(pt(signed_amp/4),fpp)
    scaled=times(scale,p)
    assert scaled[0]>0 and q[0]>0
    y=times(sinhh(scaled),inv(times(scale,sqrt(q))))
    derivative_log=add(times(times(scale,q),coth(scaled)),times(pt("-.5"),times(qp,inv(q))))
    return y,derivative_log


def variance_certificate(count):
    # Discard near origin and all diagonal triangles. Their contribution is positive.
    step=D(4)/count
    scale=times(pi_bracket(),inv(pt(3)))
    cells=[]
    for i in range(count//16,count):
        u=(i*step,(i+1)*step)
        y1,l1=clock_boxes(u,scale,D(".18"))
        y2,l2=clock_boxes(u,scale,D("-.18"))
        difference=add(l1,times(pt(-1),l2))
        abs_lower=max(D(0),difference[0],-difference[1])
        g2=times(y1,y2)
        assert g2[0]>0
        cells.append((max(D(0),abs_lower**2*g2[0]/4-PAD),1/g2[1]-PAD))
    later=D(0)
    excess=D(0)
    for source, green in reversed(cells):
        excess+=source*step*later
        later+=green*step
    assert excess>0
    bound=(1+excess-PAD*count**2).ln()/3-PAD
    return float(bound)


def V(u, sign):
    x=u/4
    b=4*x*(1-x)
    bp=4-8*x
    fp=4*b**3*bp
    fpp=12*b*b*bp*bp-32*b**3
    fppp=24*b*bp**3-288*b*b*bp
    d=sign*.18
    q=1+d*fp
    return (math.pi/3*q)**2-.5*(d/16*fppp)/q+.75*((d/4*fpp)/q)**2


def solve(n):
    h=4/n
    y,v=0.,1.
    def mean(u):
        return (V(u,1)+V(u,-1))/2
    for i in range(n):
        a,m,b=mean(i*h),mean((i+.5)*h),mean((i+1)*h)
        ky1,kv1=v,a*y
        ky2,kv2=v+h/2*kv1,m*(y+h/2*ky1)
        ky3,kv3=v+h/2*kv2,m*(y+h/2*ky2)
        ky4,kv4=v+h*kv3,b*(y+h*ky3)
        y+=h/6*(ky1+2*ky2+2*ky3+ky4)
        v+=h/6*(kv1+2*kv2+2*kv3+kv4)
    a=math.pi/3
    return math.log(y/(math.sinh(4*a)/a))/3


def coast():
    m,h=1,16/7
    half=.002
    def roots(M,H):
        d=math.sqrt(M*M-M/H)
        return (M/H)/(M+d),M+d
    a,b=roots(m-half,h-half),roots(m+half,h+half)
    scale=math.pi/3
    def logy(x):
        return math.log(math.sinh(4*scale*math.sqrt(x))/(scale*math.sqrt(x)))
    d=math.sqrt((9/4)**2-4*27/28)
    triple_a=[.5,1.,1.5]
    triple_b=[.75,(9/4-d)/2,(9/4+d)/2]
    def moments(xs):
        return [sum(xs)/3,sum(1/x for x in xs)/3]
    assert all(math.isclose(x,y,rel_tol=1e-14) for x,y in zip(moments(triple_a),moments(triple_b)))
    triple_delta=sum(logy(x)-logy(y) for x,y in zip(triple_a,triple_b))/6
    assert abs(triple_delta)>.0001
    return {"squared_slopes":roots(m,h),
            "exact_extrema_boxes":[[b[0],a[0]],[a[1],b[1]]],
            "entropy_gap":(logy(m)-.5*(logy(.25)+logy(1.75)))/3,
            "three_lane_competitor":{"squared_slopes":[triple_a,triple_b],
                 "same_moments":moments(triple_a),"first_minus_second_total_entropy":triple_delta}}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-13)


def run():
    estimates=[solve(n) for n in (256,512,1024)]
    certified=[variance_certificate(n) for n in (256,512)]
    assert 0<certified[0]<certified[1]<estimates[-1]
    assert abs(estimates[-1]-estimates[-2])<1e-7
    return {"driven_RK4":estimates,"driven_nonperturbative_Volterra_entropy_lower_bounds":certified,
            "coasting":coast()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    flags=parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--check",action="store_true")
    flags.add_argument("--write",action="store_true")
    result=run()
    path=HERE/"independent_results.json"
    if parser.parse_args().write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        assert equal(result,json.loads(path.read_bytes()))
        print("2969 coasting inverse, RK4 and geometric-mean variance certificate verified")
