"""Apply the two handed probes to the occupied bands of the actual four-site ring."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def unitaries(matrices, a):
    energy, basis=np.linalg.eigh(matrices)
    return (basis*np.exp(1j*a*energy)[...,None,:])@basis.conj().swapaxes(-1,-2)


def ring_rise(u,v,t):
    # Singular values of UV-VU are 2 |sin(theta_l/2)|. Stable at small angle.
    diff=u@v-v@u
    singular=np.linalg.svd(diff,compute_uv=False)
    angles=np.arcsin(np.clip(singular/2,0,1))
    return 4*t*np.sum(np.sin(angles/4)**2,axis=-1)


def raw_ring_rise(u,v,t):
    n=len(u)
    h=np.zeros((4*n,4*n),complex)
    for j,link in enumerate((u,v,u.conj().T,v.conj().T)):
        k=(j+1)%4
        h[k*n:(k+1)*n,j*n:(j+1)*n]=-t*link
        h[j*n:(j+1)*n,k*n:(k+1)*n]=-t*link.conj().T
    return float(np.linalg.eigvalsh(h)[:n].sum()+2*n*t)


def prepared(x, columns):
    n=len(x)
    arr=np.zeros((len(columns),n+1,n+1),dtype=complex)
    arr[:,:n,:n]=x
    arr[:,:n,n]=columns
    arr[:,n,:n]=columns.conj()
    return arr


def material(q, vectors, weights, cfg):
    sx=np.array([[0,1],[1,0]],complex)
    sy=np.array([[0,-1j],[1j,0]],complex)
    x=np.kron(np.eye(2),sx)
    y=-np.kron(np.diag(q),sy)/2
    eps=cfg["relative_probe_column"]
    t=cfg["fast_hop"]
    n=len(x)
    desired=1j*(x@y-y@x)
    ideal=np.sum(vectors.conj()*(vectors@desired.T),axis=1).real
    rows=[]
    for a in cfg["angle_steps"]:
        readings=[]
        for i in range(0,len(vectors),512):
            block=vectors[i:i+512]
            u=unitaries(prepared(x,eps*block),a)
            vp=unitaries(prepared(y,1j*eps*block),a)
            vm=unitaries(prepared(y,-1j*eps*block),a)
            plus=ring_rise(u,vp,t)
            minus=ring_rise(u,vm,t)
            if i==0:
                for v,fast in ((vp,plus),(vm,minus)):
                    assert abs(raw_ring_rise(u[0],v[0],t)-fast[0])<2e-13
            readings.extend(8*(plus-minus)/(6*t*a**4*eps**2))
        z=np.asarray(readings)
        p2=n*(n+1)*float(weights@(z*z))
        p4=(math.prod(range(n,n+4))*float(weights@(z**4))-3*p2**2)/6
        rows.append({"a":a,"max_deviation_in_chiral_reading":float(max(abs(z-ideal))),
                     "second_trace_estimator":p2,"fourth_trace_estimator":p4,
                     "inferred_magnetic_W":24*p4})
    expected=24*float(np.trace(np.linalg.matrix_power(desired,4)).real)
    assert rows[-1]["max_deviation_in_chiral_reading"]<rows[0]["max_deviation_in_chiral_reading"]/35
    return rows,expected


def calculate(cfg):
    spec=importlib.util.spec_from_file_location("work_quadrature",HERE/cfg["quadrature_code"])
    probe=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    previous=json.loads((HERE/cfg["quadrature_and_sources"]).read_bytes())
    vs,weights=probe.exact_haar(4,previous["quadrature"]["simplex_order"],previous["quadrature"]["phase_order"])
    mats=[material(q,vs,weights,cfg) for q in previous["plane_charges"]]
    scans=[]
    holdout=mats[1][1]/mats[0][1]
    for lhs,rhs in zip(mats[0][0],mats[1][0]):
        estimator=rhs["inferred_magnetic_W"]/lhs["inferred_magnetic_W"]
        scans.append({"a":lhs["a"],"inferred_holdout_ratio":estimator,
                      "relative_to_matrix_ratio":estimator/holdout-1,
                      "material_A":lhs,"material_B":rhs})
    return {"true_matrix_holdout":holdout,"columns_per_setting":len(vs),"scans":scans}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-7,abs_tol=2e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=calculate(json.loads((HERE/"inputs.json").read_bytes()))
    output=HERE/"results.json"
    if parser.parse_args().check:
        assert same(data,json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3338 occupied-ring work transferred across rank-four preparations")
