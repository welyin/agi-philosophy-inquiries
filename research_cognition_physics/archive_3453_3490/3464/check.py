"""Compare a finite Hilbert-space lock with an invariant routed subspace."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
def read(file):
    return json.loads(file.read_text(encoding="utf-8"))
P=read(HERE/"inputs.json")
THETA=read(HERE/P["bands"])[-1]["root"]["angle"]
OLD=read(HERE/P["old_boxes"])
PROJ=read(HERE/P["projected"])


def band(k):
    return 2*(np.cos(THETA)*np.sin(k)-np.sin(THETA)*np.sin(3*k))


def levels(t,y,delta,port):
    n=math.sqrt(y)
    d=(n-1)/math.sqrt(2*(1+y))
    b=(n+1)/math.sqrt(2*(1+y))
    if port=="A":
        low,high,mix=y*t*(1+d*d),delta+y*t*(1+b*b),y*t*d*b
    else:
        low,high,mix=y*t*b*b,delta+y*t*d*d,-y*t*d*b
    split=np.hypot(high-low,2*mix)
    correction=2*mix**2/(split+high-low)
    return low-correction,high+correction,correction


def bulk(delta,order):
    x,w=np.polynomial.legendre.leggauss(order)
    k=(1+x)*np.pi/4
    f=band(k)
    e=np.sqrt(f[:,None,None]**2+f[None,:,None]**2+f[None,None,:]**2)
    weights=w[:,None,None]*w[None,:,None]*w[None,None,:]/8
    r=-delta*np.sum(weights*e**2/(delta**2-e**2))/4
    def lowering(y):
        return -sum(np.sum(weights*levels(-e,y,delta,p)[2]) for p in ("A","B"))
    eps=P["domain_amplitude_y"]
    h=.0001
    numerical=(lowering(1+h)+lowering(1-h))/h**2
    assert abs(numerical/r-1)<2e-8
    return {"bulk_curvature":r,"leading_large_gap":-1.5/delta,
            "equal_volume_domain_gain_per_site":(lowering(1+eps)+lowering(1-eps))/2}


def finite(row,projected,delta):
    length=row["length"]
    mesh=2*np.pi*(np.arange(length)+.5)/length
    f=band(mesh)
    transverse=f[:,None]**2+f[None,:]**2
    penalty=0.
    limiting_shift=0.
    all_terms=0.
    for f0,f1 in zip(f,np.roll(f,-1)):
        e=np.sqrt(transverse+f0*f0)
        e1=np.sqrt(transverse+f1*f1)
        dot=(transverse+f0*f1)/(e*e1)
        for sign in (1,-1):
            overlap=(1-sign*dot)/2
            xa=e+2*sign*e1
            penalty+=np.mean(overlap*(xa**2/(delta+xa)+e**2/(delta+e)))/(8*length)
            limiting_shift+=np.mean(overlap*(xa+e))/(8*length)
            all_terms+=np.mean(overlap*(1/(delta+xa)+1/(delta+e)))/length
    exact_closed=row["total_kernel"]+limiting_shift
    assert abs(limiting_shift-projected["shift"])<1e-12
    finite_kernel=exact_closed-penalty
    assert abs(finite_kernel-(row["total_kernel"]+delta/4-delta**2*all_terms/8))<1e-12
    return {"length":length,"q":row["q"],"invariant_kernel":exact_closed,
            "energy_lowering_kernel":penalty,"finite_lock_kernel":finite_kernel}


def tag(delta):
    e=float(abs(band(P["tag_momentum"])))
    out={}
    for n in P["clamped_clocks"]:
        ports={}
        v=np.array([1,n])/np.sqrt(1+n*n)
        perp=np.array([-v[1],v[0]])
        bright=np.array([1,1])/np.sqrt(2)
        dark=np.array([-1,1])/np.sqrt(2)
        for label,u in (("A",np.eye(2)+np.outer(dark,dark)),("B",np.outer(bright,bright))):
            lines=[]
            lock_gap=0.
            upper_weight=0.
            for t in (-e,e):
                mat=delta*np.outer(perp,perp)+n*n*t*u
                eig,vec=np.linalg.eigh(mat)
                lo,hi,_=levels(t,n*n,delta,label)
                assert np.max(abs(eig-[lo,hi]))<1e-12
                lines.append(float(eig[0]))
                if t<0:
                    lock_gap=float(eig[1]-eig[0])
                    upper_weight=float(abs(perp@vec[:,0])**2)
            ports[label]={"hole_energy":-lines[0],"particle_energy":lines[1],
                          "particle_minus_hole":sum(lines),"lock_excitation_at_negative_t":lock_gap,
                          "perp_occupation_negative_t":upper_weight}
        out[str(n)]=ports
    return out


def calculate():
    results={}
    for delta in P["lock_gaps"]:
        coarse,fine=[bulk(delta,n) for n in P["integration_orders"]]
        assert abs(coarse["bulk_curvature"]-fine["bulk_curvature"])<1e-12
        data=[finite(r,p,delta) for r,p in zip(OLD["finite_periodic_boxes"],PROJ["boxes"])]
        results[str(delta)]={"bulk":fine,"first_axis_mode":data,"tag":tag(delta)}
    return results


def equal(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-11,rel_tol=2e-8)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    out=calculate()
    target=HERE/"results.json"
    if parser.parse_args().check:
        assert equal(out,read(target))
        print("3464 OK: finite lock, momentum-resolved softening, clamp spectra, released loads")
    else:
        target.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
