"""Projector trace on a local link and the full Gaussian channel of a charge coupler."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def local_measure():
    # Invariants of 12*K and its z-link spectral projectors; no eigenvectors.
    shells={}
    for m in itertools.product(range(6),repeat=3):
        v=[(0,1,3,4,3,1)[j] for j in m]
        q=sum(v)
        if not q:
            continue
        a=[12+i for i in v]
        trace=sum(t*(q-vi) for t,vi in zip(a,v))
        product=q*sum(v[i]*a[(i+1)%3]*a[(i+2)%3] for i in range(3))
        disc=trace**2-4*product
        pz=1-v[2]/q
        if disc==0:
            values=[(trace/24,pz)]
        else:
            gap=math.sqrt(disc)
            lower=(trace-gap)/2
            upper_weight=((a[0]*v[1]+a[1]*v[0])-lower*pz)/gap
            values=[(lower/12,pz-upper_weight),((trace+gap)/24,upper_weight)]
        for e,w in values:
            key=round(e,10)
            shells[key]=shells.get(key,0)+w
    bright=sorted(k for k,w in shells.items() if w>1e-8)
    assert abs(sum(shells.values())-430/3)<1e-10
    idx=bright.index(round(32/3,10))
    assert abs(shells[bright[idx]]-1)<1e-13
    return np.sqrt(bright),np.array([shells[k] for k in bright]),idx+1


def restricted_exp_coefficients(t,s,N,M):
    # Coherent-input, coherent-output generating function. Each formal variable
    # is needed only to first degree, so a four-bit mask represents its power.
    def square(a,b):
        poly=np.zeros(16,complex)
        for i in range(4):
            for j in range(4):
                if i!=j:
                    poly[(1<<i)|(1<<j)]+=a[i]*b[j]
        return poly
    # Variables alpha, alpha*, beta, beta*.
    b=[-t,-s,1,0]
    bc=[-s.conjugate(),-t.conjugate(),0,1]
    D=(1+N)**2-abs(M)**2
    L=(-(1+N)*square(b,bc)+(M.conjugate()*square(b,b)+M*square(bc,bc))/2)/D
    L[3]+=1
    L[12]+=1
    zz=1/math.sqrt(D)
    return (zz,(zz*L[12]).real,
            (zz*.5*sum(L[i]*L[15^i] for i in range(1,15))).real,
            zz*L[9])


def exp_integral(values,duration):
    y=values*duration
    out=np.full(y.shape,duration,complex)
    mask=abs(y)>1e-13
    out[mask]=duration*np.expm1(y[mask])/y[mask]
    return out


def analyze(dev,src,charge):
    p,weights,A=local_measure()
    frequencies=p*dev["f0_Hz"]
    fstar=frequencies[A-1]
    rates=src["swap_rate_Hz"]*np.sqrt(weights*frequencies/fstar)
    dim=len(p)+1
    H=np.diag(np.r_[fstar,frequencies])
    H[0,1:]=H[1:,0]=rates
    B=np.zeros_like(H)
    if charge:
        B[0,1:]=B[1:,0]=-rates
    damping=np.zeros(dim)
    damping[[0,A]]=1/src["common_population_lifetime_s"]
    drift=-2j*np.pi*np.block([[H,B],[-B,-H]])-np.diag(np.tile(damping,2)/2)
    vals,V=np.linalg.eig(drift)
    left=V[A,:,None]*np.linalg.inv(V)
    tau=1/(4*src["swap_rate_Hz"])
    carrier=np.exp(2j*np.pi*fstar*tau)
    evolved=(np.exp(vals*tau)@left)*carrier
    u,v=evolved[:dim],evolved[dim:]
    int_abs=exp_integral(vals[:,None]+vals.conj()[None,:],tau)
    int_mix=exp_integral(vals[:,None]+vals[None,:],tau)
    n_vac=0.
    comm_noise=0.
    m_vac=0j
    for j in (0,A):
        uj,vj=left[:,j],left[:,j+dim]
        n_vac+=damping[j]*(vj@int_abs@vj.conj()).real
        m_vac+=damping[j]*(uj@int_mix@vj)*carrier**2
        comm_noise+=damping[j]*(uj@int_abs@uj.conj()-vj@int_abs@vj.conj()).real
    assert abs(np.vdot(u,u)-np.vdot(v,v)+comm_noise-1)<5e-10
    result=[]
    survive=math.exp(-damping[A]*tau)
    for temp in dev["temperatures_K"]:
        n=np.r_[0.,1/np.expm1(dev["Planck_Js"]*frequencies/(dev["Boltzmann_J_per_K"]*temp))]
        N=float(abs(u)**2@n+abs(v)**2@(n+1)+n_vac)
        M=(u*v)@(2*n+1)+m_vac
        assert N*(N+1)>=abs(M)**2-1e-12
        f00,f10,f11,coh=restricted_exp_coefficients(u[0],v[0],N,M)
        F=(survive*f00+(1-survive)*f10+f11
           +2*math.sqrt(survive)*src["relative_phase_visibility"]*(1j*coh).real)/4
        result.append({"T_K":temp,"vacuum_source_output_noise":N,"anomalous_moment_abs":abs(M),
                       "Bell_overlap_all_trials":F})
    return result


def calculate():
    cfg=load(HERE/"inputs.json")
    dev=load(HERE/cfg["network"])
    src=load(HERE/cfg["three_modes"])
    assert np.allclose(restricted_exp_coefficients(-1j,0j,0.,0j),[1,0,1,-1j])
    passive=analyze(dev,src,False)
    direct=analyze(dev,src,True)
    assert all(t["Bell_overlap_all_trials"]>.975 for t in direct)
    return {"passive":passive,"charge_charge_with_bare_markov_losses":direct}


def compare(a,b):
    for label in a:
        assert len(a[label])==len(b[label])
        for x,y in zip(a[label],b[label]):
            assert x.keys()==y.keys()
            for k in x:
                np.testing.assert_allclose(x[k],y[k],atol=2e-11,rtol=3e-8)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=calculate()
    if parser.parse_args().check:
        compare(result,load(HERE/"independent_results.json"))
        print("3698 link spectral measure, thermal Gaussian channel and held-out Bell overlap verified")
    else:
        print(json.dumps(result,indent=2))
