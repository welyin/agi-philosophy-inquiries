"""Two chiral CAR orbitals, explicit finite pump, and noisy energy-bearing number pointers."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def mat_source(mass, momentum, thermal):
    E=math.hypot(mass,momentum)
    h=np.array([[-momentum,mass],[mass,momentum]])
    form=np.array([[0,mass/4],[mass/4,momentum]])
    c=np.zeros((2,4,4))
    for j in [0,1]:
        for k in range(4):
            if k & (1<<j):
                c[j,k^(1<<j),k]=(-1)**((k&((1<<j)-1)).bit_count())
    def lift(M):
        return sum(M[j,k]*c[j].T@c[k] for j in range(2) for k in range(2))
    Ep,vec=np.linalg.eigh(h)
    vminus, vplus=vec[:,0],vec[:,1]
    # Fix the otherwise arbitrary phase relative to the paid pulse.
    if np.vdot(vminus, form@vplus)<0:
        vminus=-vminus
    minus=np.array([0,*vminus,0])
    plus=np.array([0,*vplus,0])
    number=lift(np.eye(2))
    P=momentum*(number-np.eye(4))
    H=lift(h)+E*np.eye(4)
    K=lift(form)-np.vdot(vminus,form@vminus)*np.eye(4)
    off=float(plus@K@minus)
    assert abs(off-mass*momentum/(4*E))<1e-12
    assert np.linalg.norm(P@minus)+np.linalg.norm(P@plus)<1e-13
    positive=np.outer(plus,plus)
    # Blindness of the conservation test on one positive-frequency sector;
    # the source value on it need not vanish.
    assert np.linalg.norm(positive@(H@K-K@H)@positive)<1e-12
    W=2*E*np.diag(np.arange(5))
    Htot=np.kron(H,np.eye(5))+np.kron(np.eye(4),W)
    vacuum_pump=np.kron(minus,np.array([0,.5,.5,.5,.5]))
    NR=lift(np.diag([0,1]))
    NS=lift(np.ones((2,2))/2)
    assert np.allclose(lift(form),momentum*NR+mass/2*NS-mass/4*number)
    for effect in (NR,NS):
        assert np.allclose(P@effect,effect@P)
    nodes,weights=np.polynomial.legendre.leggauss(72)
    weights=weights*(1+np.cos(np.pi*nodes))
    weights/=weights.sum()
    halfwidth=math.pi/(24*E)
    centers=[math.pi/(4*E),3*math.pi/(4*E)]
    Hvals,Hvec=np.linalg.eigh(H)
    checks={}
    for sign in (-1,1):
        X=np.zeros((20,20))
        for k in range(1,5):
            a=np.kron(minus,np.eye(5)[k])
            b=np.kron(plus,np.eye(5)[k-1])
            X+=np.outer(a,b)+np.outer(b,a)
        U=np.eye(20)+(math.cos(math.pi/4)-1)*(X@X)+1j*sign*math.sin(math.pi/4)*X
        assert np.linalg.norm(U.conj().T@U-np.eye(20))<1e-12
        assert np.linalg.norm(Htot@U-U@Htot)<1e-11
        state=(U@vacuum_pump).reshape(4,5)
        rho=state@state.conj().T
        assert abs(np.trace(H@rho).real-E)<1e-12
        assert abs(np.trace(P@P@rho))<1e-12
        assert abs(abs(plus@rho@minus)-3/8)<1e-12
        out=[]
        for center in centers:
            field=np.zeros_like(rho)
            for node,weight in zip(nodes,weights):
                t=center+halfwidth*node
                z=(Hvec*np.exp(-1j*Hvals*t))@Hvec.T
                field+=weight*z@rho@z.conj().T
            raw=float(np.trace(K@field).real)
            for p in thermal:
                def restored(effect):
                    incident=np.array([np.trace(effect@field).real, np.trace((np.eye(4)-effect)@field).real])
                    # When clicked, level W=1 moves to 0/2 and D flips; on no click W stays at 1.
                    out_D=incident[0]*(1-p)+incident[1]*p
                    return (out_D-p)/(1-2*p)
                reconstructed=momentum*restored(NR)+mass/2*restored(NS)-mass/4-vminus@form@vminus
                assert abs(reconstructed-raw)<1e-12
            out.append(raw)
        checks[str(sign)]=out
    gap=abs((checks["1"][0]-checks["-1"][0])-(checks["1"][1]-checks["-1"][1]))
    bound=4*(3/4)*off*math.cos(math.pi/12)
    assert gap>bound
    return {"mass":mass,"momentum":momentum,"offdiagonal":off,"finite_pump_visibility":.75,
            "all_windows_normal_ordered_source_per_a":checks,"doubled_contrast":gap,"lower":bound}


def audit():
    old=json.loads((HERE/"../../archive_2787_2802/2791/results.json").read_text(encoding="utf-8"))
    probs=[r["resulting_high_excitation"] for r in old["cases"].values()]
    targets=[mat_source(1,.75,probs),mat_source(4,3,probs)]
    rng=np.random.default_rng(421)
    B=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3))
    A=(B+B.conj().T)/2
    def measurement(u):
        return float(np.vdot(u,A.T@u).real)
    rays=np.eye(3,dtype=complex)
    canon=np.diag([measurement(u) for u in rays]).astype(complex)
    for j in range(3):
        for k in range(j+1,3):
            base=(canon[j,j]+canon[k,k])/2
            x=measurement((rays[j]+rays[k])/math.sqrt(2))-base
            y=base-measurement((rays[j]+1j*rays[k])/math.sqrt(2))
            canon[j,k]=x+1j*y
            canon[k,j]=canon[j,k].conjugate()
    defect=float(np.linalg.norm(canon-A.T))
    assert defect<1e-12
    return {"round":2812,"status":"PASS","finite_Fock_runs":targets,
            "transposed_flavor_tomography_error":defect}


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a: check(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): check(x,y)
    elif isinstance(a,float):
        np.testing.assert_allclose(a,b,atol=2e-12,rtol=1e-10)
    else:
        assert a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=audit()
    out=HERE/"independent_results.json"
    if args.write:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    if args.check:
        check(json.loads(out.read_text(encoding="utf-8")),result)
    print("2812 independent PASS")
