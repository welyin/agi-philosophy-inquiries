"""A finite-torus nonlinear certificate and two initially degenerate particle-hole lines."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent


def band(k,angle):
    return 2*(np.cos(angle)*np.sin(k)-np.sin(angle)*np.sin(3*k))


def derivative(k,angle):
    return 2*(np.cos(angle)*np.cos(k)-3*np.sin(angle)*np.cos(3*k))


def eta_value(angle,n):
    nodes,weights=np.polynomial.legendre.leggauss(n)
    k=np.pi*(nodes+1)/4
    x,y,z=np.ix_(band(k,angle),band(k,angle),band(k,angle))
    a,b,c=np.ix_(np.sin(k)**2,np.sin(k)**2,np.sin(k)**2)
    w=weights[:,None,None]*weights[None,:,None]*weights[None,None,:]/8
    e=np.sqrt(x*x+y*y+z*z)
    return np.sum(w*e)/np.sum(w*e*(a+b+c)/3)


def finite(n,twists,angle,eta):
    ks=[2*np.pi*(np.arange(n)+phi)/n for phi in twists]
    x,y,z=np.ix_(*[band(k,angle) for k in ks])
    a,b,c=np.ix_(*[np.sin(k)**2 for k in ks])
    mismatch=np.mean(np.sqrt(x*x+y*y+z*z)*(1-eta*(a+b+c)/3))
    elastic=.1*4*np.sin(np.pi/n)**2
    stability=elastic-2*max(mismatch,0.)
    assert stability>0
    return dict(length=n,twist_fractions=twists,energy_mismatch=mismatch,
                uniform_curvature=-mismatch/4,global_variance_floor=stability)


def lines(angle,eta):
    energy=band(np.pi/2,angle)
    lo,hi=0.,np.pi/2
    for _ in range(56):
        mid=(lo+hi)/2
        if band(mid,angle)*np.sqrt(3)<energy: lo=mid
        else: hi=mid
    kd=(lo+hi)/2
    momenta=[np.array([np.pi/2,0,0]),np.full(3,kd)]
    drive=np.array([0.,1.,-1.])/np.sqrt(2)
    pauli=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
    rows=[]
    for clock in (.8,1.,1.2):
        dark=(clock-1)**2/(2*(1+clock**2))
        measurements=[]
        for k in momenta:
            f=band(k,angle)
            cost=np.mean(np.sin(k)**2)
            scale=clock**2*(1+dark*(1-eta*cost))
            ds=-clock**2*dark*eta*(drive@np.sin(2*k))/3
            h=np.einsum("a,aij->ij",scale*f,pauli)
            current=np.einsum("a,aij->ij",scale*drive*derivative(k,angle)+ds*f,pauli)
            e,v=np.linalg.eigh(h)
            strength=abs(v[:,1].conj()@current@v[:,0])**2
            assert strength>.1
            measurements.append(dict(Q=cost,pair_frequency=e[1]-e[0],transverse_current_strength=strength))
        diff=measurements[1]["pair_frequency"]-measurements[0]["pair_frequency"]
        formula=-2*energy*clock**2*dark*eta*(measurements[1]["Q"]-measurements[0]["Q"])
        assert abs(diff-formula)<3e-14
        rows.append(dict(clock=clock,axial=measurements[0],diagonal=measurements[1],
                         diagonal_minus_axial=diff))
    return dict(diagonal_component=kd,uniform_energy=energy,measurements=rows)


def run():
    angle=json.loads((BASE.parent/"../archive_3387_3421/3417/results.json").read_text(encoding="utf-8"))[-1]["root"]["angle"]
    eta=eta_value(angle,64)
    assert abs(eta-eta_value(angle,40))<1e-11
    return dict(eta=eta,finite=[finite(n,t,angle,eta) for n in (12,24,48,96)
                                 for t in ((.5,.5,.5),(.0625,.0625,.0625))],
                heldout_lines=lines(angle,eta))


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for p,q in zip(a,b): compare(p,q)
    else: assert math.isclose(a,b,rel_tol=5e-8,abs_tol=4e-12),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=run()
    path=BASE/"independent_results.json"
    if args.check:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("PASS 3465 independent")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
