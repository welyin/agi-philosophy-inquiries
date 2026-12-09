"""Unboosted physical oscillator basis, exact projected optical displacement."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
MU,OM,J=50,.0125,.1
K=128*2*math.pi/400
TAU=math.pi/(4*J)
ARR=.18109005315368204
QH=1/(1+math.exp(.4))-1/(1+math.exp(3))


def associated_laguerre(n,m,x):
    a,b=1.,1+m-x
    for j in range(2,n+1):
        a,b=b,((2*j-1+m-x)*b-(j+m-1)*a)/j
    return b if n else a


def displacement(N,d):
    D=np.zeros((N,N),complex)
    for i in range(N):
        for j in range(i+1):
            k=i-j
            norm=math.exp((math.lgamma(j+1)-math.lgamma(i+1)-d*d)/2)
            D[i,j]=D[j,i]=norm*(1j*d)**k*associated_laguerre(j,k,d*d)
    return D


def projections(N):
    # Integrate both half-axes directly. Harmonic oscillator polynomial wavefunctions,
    # with oscillator coordinate xi and cutoff 16; compare different quadrature orders.
    def integ(order):
        x,w=np.polynomial.legendre.leggauss(order)
        x=(x+1)*8
        w=w*8
        u=np.zeros((N,x.size))
        u[0]=np.exp(-x*x/2)*math.pi**(-.25)
        u[1]=math.sqrt(2)*x*u[0]
        for n in range(2,N):
            u[n]=math.sqrt(2/n)*x*u[n-1]-math.sqrt((n-1)/n)*u[n-2]
        half=(u*w)@u.T
        parity=(-1.)**np.arange(N)
        return half-half*parity[:,None]*parity[None,:]
    p=integ(160)
    np.testing.assert_allclose(p,integ(128),atol=1e-12)
    return p


def run(N,mount):
    d=mount*K/math.sqrt(2*MU*OM)
    D=displacement(N,d)
    h0=np.tile(OM*np.arange(N),2)
    V=np.zeros((2*N,2*N),complex)
    V[N:,:N]=-J*D; V[:N,N:]=-J*D.conj().T
    e,u=np.linalg.eigh(np.diag(h0)+V)
    pulse=(u*np.exp(-1j*TAU*e))@u.conj().T
    psi=pulse[:,0]
    work1=-np.vdot(psi,V@psi).real
    s=projections(N)
    rows={}
    for f in [.25,.5,1]:
        dark=psi*np.exp(-2j*math.pi*f*h0/OM)
        end=pulse@dark
        for name,vec,w in [("one",dark,work1),("two",end,work1+np.vdot(dark,V@dark).real-np.vdot(end,V@end).real)]:
            if name=="one" and f!=.25: continue
            p3=np.vdot(vec[N:],vec[N:]).real
            signed=np.vdot(vec[N:],s@vec[N:]).real
            energy=abs(vec)**2@h0
            assert abs(energy-w)<2e-12
            rows[f"{f}/{name}"]={"Q_cold":ARR*QH*p3,"signed_heat":ARR*QH*signed,
                 "joint_plus_probability":ARR*(p3+signed)/2,
                 "support_impulse":ARR*K*p3,"work":ARR*w}
    return rows


def get():
    N=48
    d=(K/2)/math.sqrt(2*MU*OM)
    z=(2*d*(1+OM*TAU))**2
    poisson=z**N/math.factorial(N)/(1-z/(N+1))
    tail=math.exp(2*J*TAU)*math.sqrt(poisson)
    setups={}
    for m in [.5,-.5,0.]:
        p=run(N,m)
        p2=run(36,m)
        for i in p:
            np.testing.assert_allclose(list(p[i].values()),list(p2[i].values()),atol=3e-12)
        setups[str(m)]=p
    return {"initial_CM_kinetic_and_final_CM_kinetic":(K/2)**2/(2*200),
            "poisson_parameter_bound":z,"exact_unprojected_tail_norm_upper":tail,
            "truncated_evolution_norm_error_upper":(1+2*J*TAU)*tail,"mounts":setups}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    else: assert math.isclose(a,b,rel_tol=1e-9,abs_tol=0 if 0<abs(a)<1e-15 else 2e-12)


if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    p=HERE/"independent_results.json"; res=get()
    if args.check:
        compare(json.loads(p.read_text(encoding="utf-8")),res);print("2966 unboosted optical kick and analytic Fock-tail test OK")
    else:p.write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")
