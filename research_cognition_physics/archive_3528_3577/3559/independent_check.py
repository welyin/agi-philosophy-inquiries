"""Two unfrozen shear modes of the same exchange triangle, including exact bond lengths."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
QZERO=.1
TIMES=(.3,1.,3.,6.)


def quadrature(n,cut):
    # x is measured in oscillator units; physical Q=sqrt(2)*QZERO*x.
    x,w=np.polynomial.hermite.hermgauss(n)
    phi=np.zeros((n,cut+1))
    phi[:,0]=np.sqrt(w/math.sqrt(math.pi))
    phi[:,1]=math.sqrt(2)*x*phi[:,0]
    for m in range(1,cut):
        phi[:,m+1]=(math.sqrt(2)*x*phi[:,m]-math.sqrt(m)*phi[:,m-1])/math.sqrt(m+1)
    return math.sqrt(2)*QZERO*x,phi


def run(cut,nodes,linear):
    labels=[(j,m-j) for m in range(cut+1) for j in range(m+1)]
    lookup={v:i for i,v in enumerate(labels)}
    N=len(labels)
    q,phi=quadrature(nodes,cut)
    basis=np.stack([np.outer(phi[:,x],phi[:,y]).ravel() for x,y in labels],axis=1)
    assert np.max(abs(basis.T@basis-np.eye(N)))<2e-13
    q1,q2=(v.ravel() for v in np.meshgrid(q,q,indexing="ij"))
    radius=np.hypot(q1,q2)
    fac=np.divide(np.sinh(2*radius),radius,out=2*np.ones_like(radius),where=radius>1e-20)
    vertices=np.array([[0.,0.],[1.,0.],[.5,math.sqrt(3)/2]])
    real=np.array([[1.,-1.,0.],[1.,1.,-2.]])/np.array([[math.sqrt(2)],[math.sqrt(6)]])
    w=np.exp(2j*np.pi/3)
    plus=real@np.array([1.,w,w*w])/math.sqrt(3)
    minus=plus.conj()
    oscillator=np.diag([sum(l)+1 for l in labels])
    h=np.kron(oscillator,np.eye(2)).astype(float)
    for i,j in ((0,1),(1,2),(2,0)):
        ex,ey=vertices[j]-vertices[i]
        projection=(ex*ex-ey*ey)*q1+2*ex*ey*q2
        if linear:
            hopping=1-projection
        else:
            length=np.sqrt(np.cosh(2*radius)+fac*projection)
            hopping=np.exp(1-length)
        v=real[:,i]-real[:,j]
        h+=np.kron(basis.T@(hopping[:,None]*basis),np.outer(v,v))
    ang=np.zeros((N,N),complex)
    for i,(a,b) in enumerate(labels):
        if a>0:
            j=lookup[a-1,b+1]
            ang[j,i]=1j*math.sqrt(a*(b+1))
            ang[i,j]=np.conj(ang[j,i])
    m,orbit=np.linalg.eigh(ang)
    m=np.rint(m).astype(int)
    h0=np.kron(oscillator,np.eye(2))
    eig,vec=np.linalg.eigh(h)
    rows=[]
    signs=[]
    for sign,spin in ((1,plus),(-1,minus)):
        initial=np.zeros(2*N,complex)
        initial[:2]=spin
        spec=vec.T@initial
        e0=np.vdot(initial,h@initial).real
        for t in TIMES:
            psi=(vec@(np.exp(-1j*eig*t)*spec)).reshape(N,2)
            cmn=orbit.conj().T@psi@np.stack((plus.conj(),minus.conj()),axis=1)
            prob=abs(cmn)**2
            l_mean=float(m@np.sum(prob,axis=1))
            c_mean=float(np.sum(prob[:,0]-prob[:,1]))
            wrong=(2*m[:,None]+np.array([1,-1])[None,:]-sign)%3!=0
            assert sum(prob[wrong])<8e-21
            if linear:
                assert abs(l_mean+(c_mean-sign)/2)<5e-12
            eosc=float(np.sum(abs(psi)**2*np.diag(oscillator)[:,None]))
            interaction=float(np.vdot(psi.ravel(),(h-h0)@psi.ravel()).real)
            assert abs(eosc+interaction-e0)<6e-12
            row=dict(t=t,mode_angular_momentum=l_mean,spin_flip_probability=(1-sign*c_mean)/2,
                     counter_rotating_L2_flip=float(np.sum(prob[m==-2*sign,1 if sign==1 else 0])),
                     abs_L_at_least_2=float(np.sum(prob[abs(m)>=2])),
                     shear_energy_gain=eosc-1,bond_energy=interaction,
                     initial_total_energy=float(e0),symmetry_forbidden_probability=float(sum(prob[wrong])))
            if sign==1:
                rows.append(row)
            else:
                signs.append(row)
    for x,y in zip(rows,signs):
        assert abs(x["mode_angular_momentum"]+y["mode_angular_momentum"])<1e-12
        assert abs(x["shear_energy_gain"]-y["shear_energy_gain"])<1e-12
    return rows


def calculate():
    results={}
    for linear,name in ((True,"linear"),(False,"actual_distances")):
        fine=run(15,34,linear)
        other=run(11,28,linear)
        error=max(abs(a[key]-b[key]) for a,b in zip(fine,other) for key in a)
        assert error<4e-8
        results[name]=dict(rows=fine,absolute_cutoff_comparison=error)
    return dict(hbar=1.,omega=1.,uniform_mode_mass=50.,zero_point_per_component=QZERO,
                positive_chirality="(1, exp(2pi i/3), exp(4pi i/3))/sqrt(3)",
                truncations=[11,15],models=results)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=3e-8,abs_tol=3e-11),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    result=calculate()
    if parser.parse_args().check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3559 quantum shear doublet, signed transfer, exact C3 and energy verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
