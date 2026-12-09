"""Square-lattice AGM Green function, rank-two access defect, standing-wave packet propagation."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("old_independent", HERE.parent/"2938"/"independent_check.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def local_block(r):
    labels, h = old.symmetric(r,0)
    start = labels.index((2,0,0))
    permutation = [start]+[i for i in range(len(labels)) if i!=start]
    return [labels[i] for i in permutation], h[np.ix_(permutation,permutation)]-h[start,start]*np.eye(len(h))


def elliptic(m):
    a,b=1.,math.sqrt(1-m)
    for _ in range(10):
        a,b=(a+b)/2,math.sqrt(a*b)
    return math.pi/(2*a)


def steady(h,E,gamma,pole=False):
    # V changes both the centre diagonal via closed degrees and all access edges.
    m=(E/4)**2
    gr=complex(math.copysign(elliptic(m),E),-elliptic(1-m))/(2*math.pi)
    if pole:
        e,u=np.linalg.eigh(h)
        assert abs(E-e[0])<1e-12 and abs(u[0,0])>.12
        sigma=E
    else:
        e,u=np.linalg.eigh(h)
        g_station=np.dot(abs(u[0])**2,1/(E-e))
        sigma=E-1/g_station
    form=np.array([[gr,E*gr-1],[E*gr-1,E*E*gr-E]])
    vertex=np.array([[sigma,gamma-1],[gamma-1,0]])
    shell=np.array([1.,E])
    t=shell@np.linalg.solve(np.eye(2)-vertex@form,vertex@shell)
    s=1+2j*gr.imag*t
    assert abs(abs(s)-1)<1e-12 and abs(t.imag-gr.imag*abs(t)**2)<1e-12
    return dict(energy=E,green=[gr.real,gr.imag],weighted_strength=abs(1-s)**2/4,
                bright_phase=float(np.angle(s)),T=[float(t.real),float(t.imag)])


def propagate(labels,h,energy,half_size=42):
    side=2*half_size+1
    x=np.arange(-half_size,half_size+1)
    k=math.acos(-energy/4)
    a=np.where(abs(x+7)<=4,np.cos(math.pi*(x+7)/10),0)*np.exp(1j*k*x)
    b=np.where(abs(x-7)<=4,np.cos(math.pi*(x-7)/10),0)*np.exp(-1j*k*x)
    a/=np.linalg.norm(a); b/=np.linalg.norm(b)
    parity_weight = float(abs(np.vdot(a,a+a[::-1])*np.vdot(b,b+b[::-1]))/4)
    assert abs(parity_weight-.25)<1e-14
    j=np.arange(1,side+1,dtype=float)
    v=np.sqrt(2/(side+1))*np.sin(np.outer(j,j)*math.pi/(side+1))
    eps=-2*np.cos(j*math.pi/(side+1))
    d=(eps[:,None]+eps[None,:]).ravel()
    origin=np.outer(v[half_size],v[half_size]).ravel()
    init=np.r_[np.outer(v.T@a,v.T@b).ravel(), np.zeros(len(h)-1)]
    lead_size=side**2
    def apply(psi):
        lead=psi[:lead_size]; inner=psi[lead_size:]
        inside=h@np.r_[origin@lead,inner]
        return np.r_[d*lead+origin*inside[0],inside[1:]]
    scale=4+np.linalg.norm(h,2)
    mean=np.vdot(init,apply(init)).real
    data={}
    # Degree-300 Chebyshev of exp(-itH) at its real roots, evaluated by Clenshaw.
    degree=300
    theta=math.pi*(np.arange(degree+1)+.5)/(degree+1)
    grid=np.cos(theta)
    plan=2*np.cos(np.outer(np.arange(degree+1),theta))/(degree+1)
    for time in [6,11]:
        weights=plan@np.exp(-1j*time*scale*grid)
        weights[0]/=2
        y,z=np.zeros_like(init),np.zeros_like(init)
        for weight in weights[:0:-1]:
            y,z=2*apply(y)/scale-z+weight*init,y
        out=apply(y)/scale-z+weights[0]*init
        actual=np.vdot(out,apply(out)).real
        assert abs(np.linalg.norm(out)-1)<8e-12 and abs(mean-actual)<7e-12
        orb=v@out[:lead_size].reshape(side,side)@v.T
        prob=abs(orb)**2
        inside=abs(out[lead_size:])**2
        assert inside.sum()<parity_weight+1e-13
        kick=old.Q*sum(w*(2-n1+n2) for w,(n1,n2,nd) in zip(inside,labels[1:]))
        data[str(time)]=dict(cross_both=float(np.sum(prob[x>0][:,x<0])),
                             both_original_sides=float(np.sum(prob[x<0][:,x>0])),
                             nminus4=float(inside[labels.index((0,2,0))-1]),
                             closed_prob=float(inside.sum()),support_kick=float(kick))
    return {"mean_energy":float(mean),"max_capture_by_parity":parity_weight,"windows":data}


def calculate():
    config=json.loads((HERE/"inputs.json").read_bytes())
    result={}
    for name,r in [("hard",0),("separate",1),("harmonic",math.sqrt(2))]:
        labels,h=local_block(r)
        anchor=np.linalg.eigvalsh(h)[0]
        gs=[1.,config.get("joint_access_hop_ratio_control",.7)]
        result[name]=dict(anchors=[steady(h,anchor,g,True) for g in gs],
             on_shell={str(g):[steady(h,e,g) for e in [.5,1.,-2.]] for g in gs},
             flight={str(e):propagate(labels,h,e) for e in (1,-2)})
        assert abs(result[name]["anchors"][0]["bright_phase"]-result[name]["anchors"][1]["bright_phase"])<1e-13
    return result


def check(actual,stored):
    if isinstance(actual,dict):
        assert actual.keys()==stored.keys()
        for k in actual:
            check(actual[k],stored[k])
    elif isinstance(actual,list):
        assert len(actual)==len(stored)
        for x,y in zip(actual,stored):
            check(x,y)
    else:
        assert math.isclose(actual,stored,rel_tol=1e-10,abs_tol=5e-12),(actual,stored)


if __name__=="__main__":
    mode=argparse.ArgumentParser()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args=mode.parse_args()
    data=calculate()
    target=HERE/"independent_results.json"
    if args.write:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    if args.check:
        check(data,json.loads(target.read_bytes()))
        print("2941 independent AGM, access form factors and packet propagation OK")
