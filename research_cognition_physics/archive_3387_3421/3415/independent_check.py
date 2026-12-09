"""Filled, inverted, or uniformly mixed signed internal modes of the same sea."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
MASSES=((math.sqrt(5)-1)/2,(math.sqrt(5)+1)/2)


def point(s,n=80):
    theta=np.arctan(s)
    k=np.arange(n//4+1)*2*np.pi/n
    weights=np.ones(len(k))*4/n
    weights[[0,-1]]=2/n
    a,b,c=np.ix_(weights,weights,weights)
    W=a*b*c
    f=2*(np.cos(theta)*np.sin(k)-np.sin(theta)*np.sin(3*k))
    h=-2*(np.sin(theta)*np.sin(k)+np.cos(theta)*np.sin(3*k))
    g=2*(np.cos(theta)*np.cos(k)-3*np.sin(theta)*np.cos(3*k))
    v2=float(4*(1-3*s)**2/(1+s*s))
    x,y,z=np.ix_(f*f,f*f,f*f)
    gx,gy,_=np.ix_(g*g,g*g,g*g)
    h1,h2,h3=np.ix_(f*h,f*h,f*h)
    t1,t2,t3=np.ix_(h*h-f*f,h*h-f*f,h*h-f*f)
    N=h1+h2+h3
    L=t1+t2+t3
    rows=[]
    for m in MASSES:
        w=m*m+x+y+z
        e=np.sqrt(w)
        T=float(-np.sum(W*N/e)/2)
        K=float(np.sum(W*(N*N/(w*e)-L/e))/2)
        eps=float(np.sum(W*gy*(1-y/w)/(8*w*e)))
        M=float(np.sum(W*gx*gy*(1-5*x*y/w**2)/(8*w*e)))
        h2=h*h
        h2sum=h2[:,None,None]+h2[None,:,None]+h2[None,None,:]
        rows.append({"T":T,"K":K,"epsilon":eps,"M":M,"D":M-v2*eps,
                     "angle_velocity_square":float(np.sum(W*N*N/w)),
                     "interband_torque_square":float(np.sum(W*(h2sum-N*N/w)))})
    light,heavy=rows
    ratio=heavy["T"]/light["T"]
    balance={name:ratio*light[name]-heavy[name] for name in ("T","K","epsilon","M","D")}
    return {"s":s,"theta":float(theta),"v2":v2,"channels_light_heavy":rows,
            "light_weight_if_heavy_minus_one":ratio,"balanced":balance}


class I:
    """IEEE binary64 elementwise intervals, including arrays with broadcasting."""
    def __init__(self,lo,hi=None):
        self.lo=np.nextafter(lo,-np.inf)
        self.hi=np.nextafter(lo if hi is None else hi,np.inf)

    def __add__(self,b):
        return I(self.lo+b.lo,self.hi+b.hi)

    def __neg__(self):
        return I(-self.hi,-self.lo)

    def __mul__(self,b):
        a1=self.lo*b.lo
        a2=self.lo*b.hi
        a3=self.hi*b.lo
        a4=self.hi*b.hi
        return I(np.minimum(np.minimum(a1,a2),np.minimum(a3,a4)),
                 np.maximum(np.maximum(a1,a2),np.maximum(a3,a4)))

    def reciprocal(self):
        assert np.all(self.lo>0)
        return I(1/self.hi,1/self.lo)

    def sqrt(self):
        assert np.all(self.lo>0)
        return I(np.sqrt(self.lo),np.sqrt(self.hi))

    def axis(self,i):
        shapes=[(-1,1,1),(1,-1,1),(1,1,-1)]
        return I(self.lo.reshape(shapes[i]),self.hi.reshape(shapes[i]))

    def as_list(self):
        return [float(self.lo),float(self.hi)]


def rigorous_channels(smin,smax):
    n=224
    old=runpy.run_path(str(HERE.parent/"3413"/"independent_check.py"))
    grid=old["trig_grid"](n)
    t=I(np.array([a.lo for a,w in grid])/old["SCALE"],np.array([a.hi for a,w in grid])/old["SCALE"])
    counts=np.array([w for a,w in grid])
    a,b,c=np.ix_(counts,counts,counts)
    weights=a*b*c
    s=I(smin,smax)
    one,three,four=map(I,[1.,3.,4.])
    amp=(one+s*s).reciprocal()
    a=three+-(four*t)
    b=one+-(s*a)
    c=s+a
    x=four*t*b*b*amp
    dot=-(four*t*b*c*amp)
    second=four*t*c*c*amp+-x
    g0=one+-(three*s*(one+-(four*t)))
    g=four*(one+-t)*g0*g0*amp
    xx,yy,zz=[x.axis(j) for j in range(3)]
    dd=dot.axis(0)+dot.axis(1)+dot.axis(2)
    second3=second.axis(0)+second.axis(1)+second.axis(2)
    speed2=four*(one+-(three*s))*(one+-(three*s))*amp
    # exp(224*.15)>3e14; separate bounds for each one-coordinate complex continuation.
    alias={"T":6*25/3e14,"K":6*3500/3e14,"epsilon":6*1000/3e14,"M":6*2.1e6/3e14}
    def integral(item,kind):
        scale=I(weights.astype(float))
        weighted=item*scale
        max_abs=float(np.max(np.maximum(abs(weighted.lo),abs(weighted.hi))))
        length=weighted.lo.size
        # Covers a sequential sum of < length additions and the final division.
        roundoff=4*np.finfo(float).eps*length**2*max_abs/n**3
        error=roundoff+alias[kind]
        return I(weighted.lo.sum()/n**3-error,weighted.hi.sum()/n**3+error)
    out=[]
    for mass in old["masses_squared"]():
        m2=I(mass.lo/old["SCALE"],mass.hi/old["SCALE"])
        w=m2+xx+yy+zz
        inv=w.reciprocal()
        ie=w.sqrt().reciprocal()
        pref=I(.125)*g.axis(1)*inv*ie
        torque=integral(I(-.5)*dd*ie,"T")
        stiffness=integral(I(.5)*ie*(dd*dd*inv+-second3),"K")
        eps=integral(pref*(one+-(yy*inv)),"epsilon")
        mag=integral(pref*g.axis(0)*(one+-(I(5.)*xx*yy*inv*inv)),"M")
        out.append({"T":torque,"K":stiffness,"epsilon":eps,"M":mag,"D":mag+-(speed2*eps)})
    ratio=out[1]["T"]*out[0]["T"].reciprocal()
    return {"s":[smin,smax],"light_to_heavy_abs_ratio":ratio.as_list(),
            "full_balanced":{key:(I(2.)*(ratio*out[0][key]+-out[1][key])).as_list() for key in ("K","epsilon","M","D")}}


def noise(measured,n):
    light,heavy=measured["channels_light_heavy"]
    r=measured["light_weight_if_heavy_minus_one"]
    prob=(1+r)/2
    volume=n**3
    intrinsic=(light["interband_torque_square"]+heavy["interband_torque_square"])/volume
    global_classical=(1-r**2)*(2*light["T"])**2
    local_classical=(1-r**2)*light["angle_velocity_square"]/volume
    return {"box":n,"volume":volume,"probability_all_light_lower_global":prob,
            "global_branches_torque_density":[2*(heavy["T"]-light["T"]),2*(heavy["T"]+light["T"])],
            "intrinsic_variance_density":intrinsic,"global_rms":math.sqrt(intrinsic+global_classical),
            "independent_rms":math.sqrt(intrinsic+local_classical),
            "global_infinite_volume_rms":math.sqrt(global_classical)}


def run():
    bounds=[.1611,.1614]
    ends=[rigorous_channels(s,s) for s in bounds]
    box=rigorous_channels(*bounds)
    assert ends[0]["full_balanced"]["D"][0]>0>ends[1]["full_balanced"]["D"][1]
    assert all(box["full_balanced"][k][0]>0 for k in ("epsilon","K","M"))
    lo,hi=bounds
    for _ in range(42):
        middle=(lo+hi)/2
        if point(middle,128)["balanced"]["D"]>0:
            lo=middle
        else:
            hi=middle
    root=point((lo+hi)/2,128)
    return {"numerical_root_wH_minus_one":root,"endpoint_certificates":ends,"common_interval":box,
            "force_noise_wH_minus_two":[noise(point(root["s"],n),n) for n in (16,32,64,128)]}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-8,abs_tol=1e-10),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    options=parser.parse_args()
    result=run()
    path=HERE/"independent_results.json"
    if options.check:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("3415 independent --check passed")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
