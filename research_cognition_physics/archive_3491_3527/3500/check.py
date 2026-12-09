"""Enclose the three BZ integrals and certify the passive-network speed bound."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EPS = np.finfo(float).eps


def down(x):
    return np.nextafter(x, -np.inf)


def up(x):
    return np.nextafter(x, np.inf)


class Box:
    """Closed floating intervals, broadcasting over a two-dimensional momentum grid."""
    __array_priority__ = 1000

    def __init__(self, lo, hi=None):
        self.lo = np.asarray(lo, dtype=float)
        self.hi = self.lo if hi is None else np.asarray(hi, dtype=float)

    @staticmethod
    def wrap(v):
        return v if isinstance(v, Box) else Box(v)

    def __add__(self, other):
        v = self.wrap(other)
        return Box(down(self.lo+v.lo), up(self.hi+v.hi))

    __radd__ = __add__

    def __neg__(self):
        return Box(-self.hi,-self.lo)

    def __sub__(self, other):
        return self + (-self.wrap(other))

    def __rsub__(self, other):
        return self.wrap(other) + (-self)

    def __mul__(self, other):
        v = self.wrap(other)
        a, b, c, d = self.lo*v.lo, self.lo*v.hi, self.hi*v.lo, self.hi*v.hi
        return Box(down(np.minimum(np.minimum(a,b),np.minimum(c,d))),
                   up(np.maximum(np.maximum(a,b),np.maximum(c,d))))

    __rmul__ = __mul__

    def __truediv__(self, other):
        v = self.wrap(other)
        assert np.all(v.lo>0)
        return self * Box(down(1/v.hi),up(1/v.lo))

    def sq(self):
        low = np.where((self.lo<=0)&(self.hi>=0),0,np.minimum(self.lo**2,self.hi**2))
        return Box(down(low),up(np.maximum(self.lo**2,self.hi**2)))

    def sqrt(self):
        assert np.all(self.lo > 0)
        return Box(down(np.sqrt(self.lo)), up(np.sqrt(self.hi)))

    def mean(self, axis):
        # The bound covers any reduction order and the final division, including rounding.
        n = self.lo.shape[axis]
        magnitude = np.maximum(np.max(abs(self.lo),axis=axis),np.max(abs(self.hi),axis=axis))
        pad = 4*n*EPS*(1+magnitude)
        return Box(down(np.mean(self.lo,axis=axis)-pad),up(np.mean(self.hi,axis=axis)+pad))

    def pair(self):
        return [float(self.lo), float(self.hi)]


def enclose_trig(j, order):
    # Midpoint angles use pi rounded to 34 places. Evaluate exact rational Taylor polynomials.
    pi = Fraction("3.1415926535897932384626433832795029")
    angle = (2*j+1)*pi/order
    bounds = []
    for start in (1,0):
        term = angle**start
        total = term
        for power in range(start+2,start+57,2):
            term *= -angle**2 / (power*(power-1))
            total += term
        # Taylor tail for |x|<pi and angle truncation combined are below 1e-30.
        pad = Fraction(1,10**30)
        bounds.append((down(float(total-pad)),up(float(total+pad))))
    return bounds


def integrals(m, order, trig):
    sine, cosine = (np.array([a[t] for a in trig]) for t in (0,1))
    def row(v):
        return Box(v[:,0,None],v[:,1,None])
    def col(v):
        return Box(v[None,:,0],v[None,:,1])
    sy,cy,sz,cz=row(sine),row(cosine),col(sine),col(cosine)
    accum = []
    for s,c in zip(sine,cosine):
        sx,cx=Box(*s),Box(*c)
        w = (m+3)-cx-cy-cz
        e = (sx.sq()+sy.sq()+sz.sq()+w.sq()).sqrt()
        e_sq=e.sq()
        e_cube=e*e_sq
        dv=sy*(cy+w)
        e1=sx*(cx+w)/e
        dd2= -sx.sq()+w*cx
        e2=(1+dd2-e1.sq())/e
        p2=e*e2-e1.sq()
        t0=2*(1-(dv/e).sq())
        vp=dv*cx*sy-(sx*sy).sq()
        t2=(dd2-1-p2-2*(vp-(dv/e).sq()*p2))/e_sq
        det=cx*(sy.sq()-w*cy)+sx.sq()*cy
        a=cx*cy
        eps=t0/(4*e_cube)
        mag=(t0*e2/(2*e_sq)-t2/e)*.25-a*det/e_cube-(a*sz).sq()/(2*e_cube)
        obs=(1-w/e, eps, mag)
        accum.append([v.mean(1).mean(0).pair() for v in obs])
    a=np.array(accum)
    total=Box(a[:,:,0],a[:,:,1]).mean(0)
    # Bound inherited for each kernel coefficient: 6e14/(exp(.18*320)-1)<5.80e-11.
    # Adding three magnetic coefficients and padding the occupation and electric terms.
    err=2e-10
    return [Box(down(x-err),up(y+err)) for x,y in zip(total.lo,total.hi)]


def affine_product(a, b):
    return [a[0]*b[0], a[0]*b[1]+a[1]*b[0], a[1]*b[1]]


def compute(cfg):
    ngrid=cfg["full_periodic_grid"]
    assert ngrid == 320
    trig=[enclose_trig(j,ngrid) for j in range(ngrid//2)]
    values=[integrals(m,ngrid,trig) for m in cfg["mass"]]
    occ, e, mag=zip(*values)
    w=(occ[1]-occ[2])/(occ[0]-occ[2])
    mass_coeff=[Box(1+m) for m in cfg["mass"]]
    y=[[M/v-elec,Box(1)/v] for M,v,elec in zip(mag,mass_coeff,e)]
    assert min(float(a[0].lo) for a in y)>0
    a=[w*r+(1-w)*l for l,r in zip(y[0],y[2])]
    product=affine_product(y[0],y[2])
    deficit=[u-v for u,v in zip(affine_product(y[1],a),product)]
    assert min(float(x.lo) for x in deficit)>0
    disc=deficit[1].sq()-4*deficit[0]*deficit[2]
    assert disc.hi<0
    numerator=affine_product([mag[1],Box(1)],a)
    denominator=[e[1]*a[0]+product[0],e[1]*a[1]+product[1],product[2]]
    ratios=[x/z for x,z in zip(numerator,denominator)]
    assert all(r.lo>cfg["coefficient_speed_floor"] for r in ratios)
    return {"occupation_electric_magnetic":[[v.pair() for v in row] for row in values],
            "low_endpoint_weight":w.pair(),"cleared_deficit_coefficients":[v.pair() for v in deficit],
            "quadratic_discriminant":disc.pair(),"speed_bound_coefficient_ratios":[v.pair() for v in ratios]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=compute(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    path=HERE/"results.json"
    if check:
        old=json.loads(path.read_text(encoding="utf8"))
        # Printed last bits can differ across vector-math libraries; test enclosures overlap as well.
        for key in old:
            left,right=np.asarray(result[key]),np.asarray(old[key])
            assert np.allclose(left,right,rtol=1e-9,atol=2e-13)
            assert np.all(left[...,0]<=right[...,1]) and np.all(right[...,0]<=left[...,1])
        print("3500 joint interval and matrix-pencil certificate passed")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
