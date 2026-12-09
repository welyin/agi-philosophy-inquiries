"""Exact finite-ring sector minima, elastic response and a bounded local perturbation."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PORTS = (-2,-2,-2,3,3)
ORDER = 12
PI = math.pi


def energy(L,n,k):
    common=2*math.sin(PI*n/L)/math.sin(PI/L)
    target=0 if n%2 else 6
    costs=[abs((q*k-target+6)%12-6) for q in PORTS]
    return -common*sum(math.cos(2*PI*d/(ORDER*L)) for d in costs)


def matrix(L,q,k,weakening=0):
    h=np.zeros((L,L),complex)
    for j in range(L):
        nxt=(j+1)%L
        phase=np.exp(2j*PI*q*k/ORDER) if j==L-1 else 1
        h[nxt,j]=-(1-weakening if j==0 else 1)*phase
        h[j,nxt]=h[nxt,j].conjugate()
    return h


def exact_strain(L,n,k,strain):
    return sum(float(np.linalg.eigvalsh(matrix(L,q,k,strain))[:n].sum())
               for q in PORTS)


def derivative(L,n,k):
    curvature=0
    for q in PORTS:
        momentum=(2*PI*np.arange(L)-2*PI*q*k/ORDER)/L
        energies=-2*np.cos(momentum)
        seq=np.argsort(energies)
        occ,vac=seq[:n],seq[n:]
        assert energies[vac[0]]-energies[occ[-1]]>1e-5
        for j in occ:
            for t in vac:
                amp2=(2+2*math.cos(momentum[j]+momentum[t]))/L**2
                curvature+=2*amp2/(energies[j]-energies[t])
    return -energy(L,n,k)/L,curvature


def gaps(L,n):
    values=[energy(L,n,k) for k in range(ORDER)]
    valid=[k for k,e in enumerate(values) if abs(e-min(values))<1e-10]
    gap=min(e for k,e in enumerate(values) if k not in valid)-min(values)
    return valid,gap


def sided_slopes(L,n,k):
    slopes=np.zeros(2)
    v=np.zeros((L,L))
    v[0,1]=v[1,0]=1
    for q in PORTS:
        eig,vec=np.linalg.eigh(matrix(L,q,k))
        ef=eig[n-1]
        lower=vec[:,eig<ef-1e-8]
        at_fermi=vec[:,abs(eig-ef)<1e-8]
        fill=n-lower.shape[1]
        common=float(np.trace(lower.conj().T@v@lower).real)
        part=np.linalg.eigvalsh(at_fermi.conj().T@v@at_fermi)
        slopes+=common+np.array([sum(part[-fill:]),sum(part[:fill])])
    return slopes


def run(c):
    assert tuple(c["ports"])==PORTS and c["group_order"]==ORDER
    count=0
    for L in range(c["scan_L_inclusive"][0],c["scan_L_inclusive"][1]+1):
        for n in range(1,L):
            selected,_=gaps(L,n)
            assert selected==([0] if n%2 else [2,10])
            count+=1
    records={}
    for L,n in c["parity_cases"]:
        selected,gap=gaps(L,n)
        records[f"{L},{n}"]={"k":selected,"sector_gap_J":gap,
                              "L_times_gap_J":L*gap,"minimum_E_J":energy(L,n,selected[0])}
    ex=c["strain_case"]
    L,n=ex["L"],ex["n"]
    e=ex["weakening_fraction"]
    elastic={}
    for k in ex["sector_ids"]:
        base=energy(L,n,k)
        shifted=exact_strain(L,n,k,e)
        assert abs(exact_strain(L,n,k,0)-base)<1e-10
        left,right=sided_slopes(L,n,k)
        if left-right>1e-8:
            h=1e-5
            assert abs((exact_strain(L,n,k,h)-base)/h-right)<2e-5
            assert abs((base-exact_strain(L,n,k,-h))/h-left)<2e-5
            elastic[str(k)]={"left_slope_over_J":float(left),"right_slope_over_J":float(right),
                             "energy_slope_jump":float(left-right),
                             "one_percent_delta_E_over_J":shifted-base}
            continue
        de,curv=derivative(L,n,k)
        h=1e-3
        numerical=(exact_strain(L,n,k,h)+exact_strain(L,n,k,-h)-2*base)/h**2
        assert abs(numerical-curv)<5e-6
        pred=e*de+e**2*curv/2
        elastic[str(k)]={"force_over_J":-de,"curvature_over_J":curv,
                         "one_percent_delta_E_over_J":shifted-base,"quadratic_prediction":pred}
    el=c["electric_case"]
    L,n,g=el["L"],el["n"],el["g_over_J"]
    _,gap=gaps(L,n)
    norm=L*g
    assert gap>norm
    off=norm/math.sqrt(2)
    return {"filling_cases_scanned":count,"sector_spectra":records,
            "elastic_response":elastic,"selected_minus_runner_force_over_J":
                elastic["2"]["force_over_J"]-elastic["3"]["force_over_J"],
            "electric_bound":{"sector_gap_J":gap,"norm_budget_J":norm,
                              "max_weight_outside_k_pm2":off**2/((gap-norm)**2+off**2)}}


def rounded(v):
    if isinstance(v,dict):
        return {k:rounded(x) for k,x in v.items()}
    if isinstance(v,float):
        return float(f"{v:.10g}")
    return v


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    arg=p.parse_args()
    result=rounded(run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    out=HERE/"results.json"
    if arg.check:
        assert result==json.loads(out.read_text(encoding="utf-8"))
        print("3167 OK")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

