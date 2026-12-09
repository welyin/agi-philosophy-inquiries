"""Linear response of the actual occupied four-corner bands to a moving off-diagonal coordinate."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SIGMA = np.array([[0.,1.],[1.,0.]])
ONE = np.eye(2)
ZERO = np.zeros((2,2))


def ring(angle, y, derivative=0):
    u=np.diag(np.exp(1j*angle*np.array([.5,-.5])))
    v=ONE*math.cos(y)+1j*SIGMA*math.sin(y)
    if derivative == 0:
        edges=[u,v,u.conj().T,v.conj().T]
    else:
        dv=(1j*SIGMA@v if derivative==1 else -v)
        edges=[ZERO,dv,ZERO,dv.conj().T]
    h=np.zeros((8,8),complex)
    for i,edge in enumerate(edges):
        j=(i+1)%4
        h[2*j:2*j+2,2*i:2*i+2]=-edge
        h[2*i:2*i+2,2*j:2*j+2]=-edge.conj().T
    return h


def response_spectrum(angle):
    levels, states=np.linalg.eigh(ring(angle,0))
    full=states[:,:2]
    empty=states[:,2:]
    strength=abs(empty.conj().T @ ring(angle,0,1) @ full)**2
    gap=levels[2:,None]-levels[:2]
    contact=float(np.trace(full.conj().T@ring(angle,0,2)@full).real)
    assert abs(contact-2)<2e-12
    def kernel(w):
        return contact-float(np.sum(2*gap*strength/(gap**2-w*w)))
    fd=.001
    def frozen(y):
        return np.linalg.eigvalsh(ring(angle,y))[:2].sum()
    measured=(frozen(fd)+frozen(-fd)-2*frozen(0))/fd**2
    assert abs(measured-kernel(0))<3e-7
    assert abs(kernel(0)-math.sin(angle/2)**2)<2e-13
    return {"strength_gap2":float(strength[np.isclose(gap,2)].sum()),
            "strength_gap4":float(strength[np.isclose(gap,4)].sum()),
            "inertia_correction":float(np.sum(2*strength/gap**3))}, kernel


def calculate():
    rows=[]
    for name, angles in [("coincident",[0.,0.]),("axis",[1.4,0.]),
                         ("diagonal",[1.4/math.sqrt(2)]*2),
                         ("periodic",[2*math.pi,0.])]:
        pieces=[response_spectrum(angle) for angle in angles]
        def stiffness(w):
            return sum(kernel(w) for _,kernel in pieces)
        inertia=3.
        extra=sum(p["inertia_correction"] for p,_ in pieces)
        static=stiffness(0)
        if abs(static)<1e-13:
            static=0.
        root=0.
        if static>1e-10:
            lo,hi=0.,1.95
            for _ in range(60):
                mid=(lo+hi)/2
                if stiffness(mid)>inertia*mid*mid:
                    lo=mid
                else:
                    hi=mid
            root=(lo+hi)/2
            assert abs(stiffness(root)-inertia*root**2)<3e-13
        rows.append({"configuration":name,"angles":angles,
                     "kernels_at_0_025_075": [stiffness(w) for w in (0,.25,.75)],
                     "bare_inertia":inertia, "extra_inertia":extra,
                     "adiabatic_frequency_with_bare_inertia":math.sqrt(static/inertia),
                     "low_frequency_with_induced_inertia":math.sqrt(static/(inertia+extra)),
                     "pole_below_first_particle_hole_gap":root,
                     "particle_hole_weights": [p for p,_ in pieces]})
    return {"rows":rows,"settings":"t=a=hbar=1, occupied lowest two fermion states per face, same bare rotor inertia in all cases, no scalar electric potential at corners."}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)):
        return math.isclose(a,b,abs_tol=5e-12,rel_tol=3e-9)
    return a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    output=HERE/"independent_results.json"
    data=calculate()
    if parser.parse_args().check:
        assert same(data,json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3334 occupied-band mechanical response and subgap mode verified")
