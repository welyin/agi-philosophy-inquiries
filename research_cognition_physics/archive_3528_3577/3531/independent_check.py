"""Tilted SU(2) spheres. Contract the mixed F^4 directly, independently of the source split."""
import argparse
import json
import math
from pathlib import Path
import numpy as np


HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))


def invariant(f):
    # f contains covariant 0i and ij; Lorentz metric raises the second index.
    mixed=f.copy()
    mixed[:,0]*=-1
    two=mixed@mixed
    return 24*np.trace(two@two)-6*np.trace(two)**2


def fields(axes,electric,magnetic):
    out=[]
    for i in range(3):
        f=np.zeros((7,7))
        f[0,1:]=electric*axes[:,i]
        f[1:,0]=-f[0,1:]
        j,k=(i+1)%3,(i+2)%3
        outer=np.outer(axes[:,j],axes[:,k])
        f[1:,1:]=-magnetic*(outer-outer.T)
        out.append(f)
    return out


def poly(a,b):
    options=[(1.,0.),(0.,1.),(1.,1.)]
    mat=np.empty((3,3))
    for i,ae in enumerate(options):
        for j,be in enumerate(options):
            total=0.
            for fa in fields(a,*ae):
                for fb in fields(b,*be):
                    total+=(invariant(fa+fb)+invariant(fa-fb))/2-invariant(fa)-invariant(fb)
            mat[i,j]=total
    lift=np.array([[1.,0,0],[0.,1,0],[-1.,-1,1]])
    return lift@mat@lift.T


def evolution(n):
    # Complete elliptic integral for q=cn(sqrt(2)t,1/sqrt(2)).
    a,b=1.,math.sqrt(.5)
    for _ in range(8):
        a,b=(a+b)/2,math.sqrt(a*b)
    T=math.sqrt(2)*math.pi/a
    h=T/n
    out=[]
    y=np.array([1.,0.])
    def vel(s):
        return np.array([s[1],-2*s[0]**3])
    for _ in range(n):
        out.append(y.copy())
        u=vel(y); v=vel(y+h*u/2); w=vel(y+h*v/2); z=vel(y+h*w)
        y+=h*(u+2*v+2*w+z)/6
    assert np.linalg.norm(y-out[0])<1e-9
    return np.array(out).T,T


def calculate():
    n=1024
    size_a,size_b=CFG["rank_a"],CFG["rank_b"]
    ca,cb=(size_a**2-1)/4,(size_b**2-1)/4
    amp=CFG["radius_amplitude"]
    (q,p),T=evolution(n)
    moments=np.stack([p**2,q**4,p*q**2],axis=1)
    c=p*p-q**4-1/3
    s=-2*p*q*q
    a=np.eye(6)[:,:3]
    weight=size_a*size_b*ca*cb*amp**8/9
    source_weight=432*weight
    cbars=np.fft.fft(c)/n
    sbars=np.fft.fft(s)/n
    labels={"coincident":[1.,1.,1.],"one_axis":[1.,0,0],"two_axes":[1.,1.,0],
            "orthogonal":[0.,0.,0.],"equal_angles":[1/math.sqrt(3)]*3,
            "equal_angles_reversed":[-1/math.sqrt(3),1/math.sqrt(3),1/math.sqrt(3)]}
    orientation={}
    independent=None
    for key,coses in labels.items():
        d=np.array(coses)
        b=np.vstack((np.diag(d),np.diag(np.sqrt(1-d*d))))
        m=poly(a,b)
        background=float(moments.mean(axis=0)@m@moments.mean(axis=0)*weight)
        if independent is None:
            independent=background
        assert abs(independent-background)<1e-9
        g=float(d@d)
        det=float(np.prod(d))
        out=[]
        for frac in (0.,.125,.25,.375,.5):
            other=np.roll(moments,-int(frac*n),axis=0)
            signal=float(np.mean(np.sum((moments@m)*other,axis=1))*weight-background)
            phase=2*math.pi*frac
            modes=np.fft.fftfreq(n,1/n)
            spectrum=(g-1)/2*abs(cbars)**2+det*abs(sbars)**2
            prediction=source_weight*np.sum(spectrum*np.cos(modes*phase))
            assert abs(signal-prediction)<3e-8
            derivative=-source_weight*np.sum(spectrum*modes*np.sin(modes*phase))
            sep=CFG["separations"][0]
            power=-2*math.pi*amp/T*5/(128*sep**7)*derivative
            out.append({"phase_turns":frac,"W_excess_over_uncorrelated":signal,
                        "radial_force_excess":-35*signal/(128*sep**8),"power_A":float(power)})
        orientation[key]={"sum_squared_cos":g,"oriented_volume":det,"rows":out}
    return {"mixed_W_random_phases":independent,"orientations":orientation,
            "source_scale_W":source_weight,"oscillator_T_at_unit_amplitude":T}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:verify(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):verify(x,y)
    else:
        assert math.isclose(a,b,rel_tol=3e-9,abs_tol=3e-15)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=calculate()
    path=HERE/"independent_results.json"
    if args.check:
        verify(result,json.loads(path.read_text(encoding="utf-8")))
        print("3531 independent oriented F4 response verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
