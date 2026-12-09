"""Gauge-invariant finite half-filled ring: spectroscopy, thermal response and flux matching."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def hop(conf,i,j):
    if not (conf>>j)&1 or (conf>>i)&1:
        return None
    mask=((1<<max(i,j))-(1<<(min(i,j)+1)))
    return conf^(1<<i)^(1<<j),(-1)**((conf&mask).bit_count())


def sample(par,cut):
    dimers=[]
    for sites in itertools.combinations(range(8),4):
        conf=sum(1<<i for i in sites)
        total=(conf&15).bit_count()-2
        for e in range(-cut,cut+1):
            f=total-e
            if abs(f)<=cut:
                dimers.append((conf,e,f))
    index={z:i for i,z in enumerate(dimers)}
    n=len(index)
    common=np.zeros((n,n),complex)
    plaquette=np.zeros_like(common)
    electric=np.zeros(n)
    staggered=np.zeros((n,4))
    X=np.zeros_like(common)
    Y=np.zeros_like(common)
    for j,(z,e,f) in enumerate(dimers):
        electric[j]=(e*e+f*f)/2
        for a in range(4):
            staggered[j,a]=((z>>a)&1)-((z>>(4+a))&1)
            moved=hop(z,a,4+a)
            if moved is None:
                continue
            zp,sgn=moved
            for target,mult in [((zp,e+1,f),1),((zp,e,f+1),np.exp(1j*par["relative_edge_phase"]))]:
                if target in index:
                    i=index[target]
                    common[i,j]-=par["hop"]*sgn*mult
                    common[j,i]-=par["hop"]*sgn*np.conj(mult)
        if (z,e+1,f-1) in index:
            i=index[(z,e+1,f-1)]
            plaquette[i,j]=plaquette[j,i]=1.
        for x,sign in [(0,1),(1,-1)]:
            moved=hop(z,4*x+3,4*x+2)
            if moved is not None:
                zp,sgn=moved
                i=index[(zp,e,f)]
                X[i,j]+=sgn
                Y[i,j]+=sgn*sign
    hbase=common-par["magnetic_hop"]*plaquette+par["electric_strength"]*np.diag(electric)
    mass=np.linalg.eigvalsh(np.diag(np.ones(3),1)+np.diag(np.ones(3),-1))
    delta=mass[3]-mass[2]
    Z=staggered[:,3]-staggered[:,2]
    S=Y+Y.conj().T
    gen=X-X.conj().T

    def thermal(h,mu):
        E,U=np.linalg.eigh(hbase+np.diag(staggered@mu)-h*S)
        p=np.exp(-par["inverse_temperature"]*(E-E[0]))
        p/=sum(p)
        state=(U*p)@U.conj().T
        return E,U,p,{"plaquette":float(np.trace(state@plaquette).real),
                     "electric":float(np.dot(state.diagonal().real,electric)),
                     "mass_imbalance":float(np.dot(state.diagonal().real,Z)),
                     "source_reading":float(np.trace(state@S).real)}

    e,U,w,zero=thermal(0.,mass)
    denom=e[None,:]-e[:,None]
    Sspec=U.conj().T@S@U
    Aspec=U.conj().T@gen@U
    line_residual=np.max(abs(-denom*Aspec-delta*Sspec))
    assert line_residual<1e-11
    K=np.broadcast_to(par["inverse_temperature"]*w[:,None],denom.shape).copy()
    np.divide(w[:,None]-w[None,:],denom,out=K,where=abs(denom)>1e-10)
    susceptibility=float(np.sum(K*abs(Sspec)**2)-par["inverse_temperature"]*zero["source_reading"]**2)
    assert abs(susceptibility+2*zero["mass_imbalance"]/delta)<1e-11
    finite=[]
    for field in par["source_strengths"]:
        _,_,_,direct=thermal(field,mass)
        shifted=mass.copy()
        center=.5*(mass[3]+mass[2])
        gap=math.hypot(delta/2,field)
        shifted[2:]=[center-gap,center+gap]
        _,_,_,matched=thermal(0.,shifted)
        prediction=-field/gap*matched["mass_imbalance"]
        for key in ("plaquette","electric"):
            assert abs(direct[key]-matched[key])<1e-12
        assert abs(prediction-direct["source_reading"])<1e-12
        finite.append({"h":field,"diagonal_masses":shifted.tolist(),"plaquette_predicted_from_mass_scan":
                       matched["plaquette"],"actual_plaquette_change":direct["plaquette"]-zero["plaquette"],
                       "electric_change":direct["electric"]-zero["electric"],
                       "source_predicted_from_mass_scan":prediction,"source_measured_in_model":direct["source_reading"]})
    return {"cutoff":cut,"physical_states":n,"bare_mass_eigenvalues":mass.tolist(),"baseline":zero,
            "maximum_line_identity_residual":float(line_residual),"static_susceptibility_from_all_lines":
            susceptibility,"static_prediction_from_imbalance":-2*zero["mass_imbalance"]/delta,
            "finite_source_tests":finite}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(x,b[k]) for k,x in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-9,abs_tol=2e-12)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    params=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    data=[sample(params,cut) for cut in params["electric_cutoffs"]]
    path=HERE/"results.json"
    if args.check:
        assert same(data,json.loads(path.read_text(encoding="utf8")))
        print("3412 all Gauss-sector lines, susceptibility and finite-source flux response verified.")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
