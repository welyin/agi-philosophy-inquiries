"""Outward intervals for the two symmetry axes; no trigonometric rounding required."""
from decimal import Decimal as D, localcontext


class I:
    def __init__(self, a, b=None):
        self.lo=D(str(a))
        self.hi=self.lo if b is None else D(str(b))

    def __add__(self, other):
        other=box(other)
        return wider(self.lo+other.lo,self.hi+other.hi)

    __radd__=__add__

    def __neg__(self):
        return I(-self.hi,-self.lo)

    def __sub__(self,other):
        return self+-box(other)

    def __rsub__(self,other):
        return box(other)+-self

    def __mul__(self,other):
        other=box(other)
        vals=[a*b for a in (self.lo,self.hi) for b in (other.lo,other.hi)]
        return wider(min(vals),max(vals))

    __rmul__=__mul__

    def __truediv__(self,other):
        other=box(other)
        assert other.lo>0
        return self*wider(1/other.hi,1/other.lo)

    def exp(self):
        return wider(self.lo.exp(),self.hi.exp())

    def sqrt(self):
        return wider(self.lo.sqrt(),self.hi.sqrt())


def box(x):
    return x if isinstance(x,I) else I(x)


def wider(lo,hi):
    return I(lo.next_minus(),hi.next_plus())


def axis_ratio_bounds():
    with localcontext() as ctx:
        ctx.prec=36
        eta=I(".04")
        omega=I(".5").exp()
        def stationary(s):
            y=s*s
            u=(1-y).exp()*y
            return I(4)*(-3*y).exp()/(omega*(y-1))-I(1)/(1+24*u).sqrt()
        a=I("1.12565511582","1.12565511583")
        assert stationary(I(a.lo)).lo>0 and stationary(I(a.hi)).hi<0
        half=I(".5")
        tilted=I(3).sqrt()*half
        ds=[(a*eta.exp()*x,a*(-eta).exp()*y) for x,y in
            [(1,0),(half,tilted),(-half,tilted)]]
        radial=[]
        for x,y in ds:
            rr=x*x+y*y
            r=rr.sqrt()
            t=omega*(-4*rr).exp()
            u=rr*(1-rr).exp()
            p=2*(I(1)/r-r)
            radial.append(([x,y],r,u,t,p*u,(p*p-I(2)/rr-2)*u))
        gap=(1+8*sum(row[2] for row in radial)).sqrt()
        out={}
        for k,axis in enumerate(["x","y"]):
            diag=[]
            for j in range(2):
                val=I(0)
                v=I(0)
                for d,r,u,t,du,ddu in radial:
                    n=d[j]/r
                    longitudinal=t*(64*r*r-8)-ddu/gap
                    transverse=-8*t-du/(gap*r)
                    val+=2*d[k]*d[k]*(transverse+(longitudinal-transverse)*n*n)
                    v+=2*du*d[k]*n
                diag.append(val+2*v*v/(gap*gap*gap))
            lo,hi=sorted(diag,key=lambda x:x.lo)
            assert hi.lo>lo.hi and lo.lo>0
            ratio=hi/lo
            out[f"along_{axis}_squared_fast_over_slow"]=[float(ratio.lo),float(ratio.hi)]
        return out
