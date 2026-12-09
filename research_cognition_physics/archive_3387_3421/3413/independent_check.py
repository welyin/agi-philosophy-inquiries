"""Cubic detoured transfers, full magnetic filling, and a rational sign certificate."""
import argparse
from dataclasses import dataclass
from fractions import Fraction as F
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
R = -.06534798814
MASSES = ((math.sqrt(5)-1)/2, (math.sqrt(5)+1)/2)
SCALE = 10**10


@dataclass(frozen=True)
class Interval:
    lo: int
    hi: int

    @staticmethod
    def scalar(a):
        a=F(a)*SCALE
        return Interval(math.floor(a), math.ceil(a))

    def __add__(self,b):
        return Interval(self.lo+b.lo,self.hi+b.hi)

    def __neg__(self):
        return Interval(-self.hi,-self.lo)

    def __mul__(self,b):
        t=[a*c for a in (self.lo,self.hi) for c in (b.lo,b.hi)]
        return Interval(min(t)//SCALE,-((-max(t))//SCALE))

    def inverse(self):
        assert self.lo>0
        return Interval(SCALE**2//self.hi,-((-SCALE**2)//self.lo))

    def sqrt(self):
        assert self.lo>=0
        return Interval(math.isqrt(self.lo*SCALE), math.isqrt(self.hi*SCALE)+1)


def atan_interval(x, terms):
    assert terms%2==0
    lo=sum((-1)**j*x**(2*j+1)/(2*j+1) for j in range(terms))
    return lo,lo+x**(2*terms+1)/(2*terms+1)


def sine_interval(xlo,xhi):
    def series(x,count):
        return sum((-1)**j*x**(2*j+1)/math.factorial(2*j+1) for j in range(count))
    return Interval(math.floor(SCALE*series(xlo,10)), math.ceil(SCALE*series(xhi,11)))


def trig_grid(n):
    a,b=atan_interval(F(1,5),24)
    c,d=atan_interval(F(1,239),6)
    pi_lo,pi_hi=16*a-4*d,16*b-4*c
    grid=[]
    for j in range(n//4+1):
        s=Interval.scalar(1) if j==n//4 else sine_interval(2*j*pi_lo/n,2*j*pi_hi/n)
        grid.append((s*s,2 if j in (0,n//4) else 4))
    return grid


def masses_squared():
    three,half=map(Interval.scalar,[3,F(1,2)])
    roots=Interval.scalar(5).sqrt()
    return ((three+-roots)*half,(three+roots)*half)


def certificate():
    n=64
    scalar=Interval.scalar
    one,three,four=map(scalar,[1,3,4])
    r=scalar(F(-131,2000))
    m2=masses_squared()
    weights, fsq, num=[],[],[]
    for t,weight in trig_grid(n):
        a=three+-(four*t)
        b=one+r*a
        fsq.append(four*t*b*b)
        num.append(-(four*t*a*b))
        weights.append(weight)
    lower=upper=0
    for i,w in enumerate(weights):
        for j,v in enumerate(weights):
            for k,u in enumerate(weights):
                space=fsq[i]+fsq[j]+fsq[k]
                for mass2 in m2:
                    sample=num[i]*(space+mass2).sqrt().inverse()
                    lower+=w*v*u*sample.lo
                    upper+=w*v*u*sample.hi
    grid=[F(lower,n**3*SCALE),F(upper,n**3*SCALE)]
    # One-coordinate analytic strip rho=1/5, |total integrand|<25.  Prove exp(64/5)>350000.
    assert sum(F(64,5)**k/math.factorial(k) for k in range(40))>350000
    alias=F(6*25,350000-1)
    r_change=F(16,2000)
    enclosure=[grid[0]-alias-r_change,grid[1]+alias+r_change]
    assert enclosure[1]<F(-3,100)
    return {"grid_interval_rational":[str(x) for x in grid],
            "grid_interval":[float(x) for x in grid],"strip_error_upper":float(alias),
            "r_interval":[-.066,-.065],"r_dependence_upper":float(r_change),
            "full_derivative_range":[float(x) for x in enclosure]}


def straight_bracket(r):
    n=144
    one,three,four,five,quarter=map(Interval.scalar,[1,3,4,5,F(1,4)])
    coefficient=Interval.scalar(r)
    speed2=Interval.scalar(4*(1+3*r)**2)
    m2=masses_squared()
    table=[]
    for t,weight in trig_grid(n):
        f_factor=one+coefficient*(three+-(four*t))
        g_factor=one+(three*coefficient)*(one+-(four*t))
        table.append((four*t*f_factor*f_factor, four*(one+-t)*g_factor*g_factor,weight))
    lower=upper=0
    for x,gx,wx in table:
        for y,gy,wy in table:
            xy=five*x*y
            for z,_,wz in table:
                spatial=x+y+z
                for m in m2:
                    w=spatial+m
                    v=w.inverse()
                    pref=quarter*gy*v*w.sqrt().inverse()
                    integrand=pref*(gx*(one+-(xy*v*v)) + -(speed2*(one+-(y*v))))
                    lower+=wx*wy*wz*integrand.lo
                    upper+=wx*wy*wz*integrand.hi
    # Single-axis strip rho=.2. The full two-mass integrand is bounded by 4e6.
    assert sum(F(n,5)**k/math.factorial(k) for k in range(100))>3*10**12
    err=F(6*4*10**6,3*10**12-1)
    raw=[F(lower,n**3*SCALE),F(upper,n**3*SCALE)]
    interval=[float(raw[0]-err),float(raw[1]+err)]
    return {"r":float(r),"quadrature_rational":[str(x) for x in raw],"strip_error_bound":float(err),
            "M_minus_matter_speed_squared_times_epsilon":interval}


def dispersion(p,r):
    return 2*(np.sin(p)+r*np.sin(3*p))


def weak_coefficients(r,n=96):
    p=2*np.pi*np.arange(n)/n
    f=dispersion(p,r)
    b=2*np.sin(3*p)
    velocity=2*(np.cos(p)+3*r*np.cos(3*p))
    flat=f[:,None,None]**2+f[None,:,None]**2+f[None,None,:]**2
    derivative=[]
    electric=[]
    for m in MASSES:
        E=np.sqrt(m*m+flat)
        derivative.append(float((-(f*b)[:,None,None]/E).mean()))
        electric.append(float((velocity[:,None,None]**2*(1-(f[:,None,None]/E)**2)/(4*E**3)).mean()))
    return derivative,electric


def flux(q,r,nz=64):
    """q x q magnetic torus, translated ky sectors give the same spectrum."""
    B=2*np.pi/q
    p=2*np.pi*np.arange(q)/q
    zero=dispersion(p,r)**2
    planar0=zero[:,None]+zero[None,:]
    kappa=(np.pi+B)*np.arange(q)
    shift=np.roll(np.eye(q),1,axis=1)
    third=np.roll(np.eye(q),3,axis=1)
    zsq=dispersion(2*np.pi*np.arange(nz)/nz,r)**2
    def energy(spectrum):
        return -sum(np.sqrt(m*m+spectrum+z).mean() for m in MASSES for z in zsq)/nz
    e0=energy(planar0)
    row={"q":q,"B":B}
    for name,w in (("straight",1.),("detoured",(1+np.cos(3*B))/2)):
        # Local site phase pi/2 turns +sin(k)+r sin(3k) into +cos(k)-r cos(3k).
        on=2*(np.cos(kappa)-r*w*np.cos(3*kappa))
        H=np.diag(on)+shift+shift.T-r*w*(third+third.T)
        eB=energy(np.linalg.eigvalsh(H)**2)
        row[name+"_cost"]=float(eB-e0)
        row[name+"_twice_cost_over_B2"]=float(2*(eB-e0)/B**2)
    row["difference"]=row["detoured_twice_cost_over_B2"]-row["straight_twice_cost_over_B2"]
    return row


def run():
    deriv,eps=weak_coefficients(R)
    delta=-9*R*sum(deriv)
    samples=[flux(q,R) for q in [32,64,128,256,512]]
    extra=(4*samples[-1]["difference"]-samples[-2]["difference"])/3
    m0=(4*samples[-1]["straight_twice_cost_over_B2"]-samples[-2]["straight_twice_cost_over_B2"])/3
    assert abs(extra-delta)<2e-6
    bracket=[straight_bracket(v) for v in [F(-66,1000),F(-65,1000)]]
    assert bracket[0]["M_minus_matter_speed_squared_times_epsilon"][0]>0
    assert bracket[1]["M_minus_matter_speed_squared_times_epsilon"][1]<0
    return {"r":R,"masses":MASSES,"flat_derivative_by_mass":deriv,"electric_by_mass":eps,
            "matter_squared_speed":4*(1+3*R)**2,"delta_magnetic_from_flat_derivative":delta,
            "finite_flux_data":samples,"flux_extrapolated_delta_magnetic":extra,
            "flux_extrapolated_straight_magnetic":m0,
            "flux_extrapolated_detour_squared_speed":(m0+extra)/sum(eps),
            "analytic_delta_squared_speed":delta/sum(eps),"certificate":certificate(),
            "certified_straight_bracket":bracket}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=1e-7,abs_tol=2e-9),(a,b)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    out=run()
    target=HERE/"independent_results.json"
    if args.check:
        compare(out,json.loads(target.read_text(encoding="utf-8")))
        print("3413 independent --check passed")
    else:
        target.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
