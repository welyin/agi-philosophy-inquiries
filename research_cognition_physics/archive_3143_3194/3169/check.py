"""Exact total-spin sector minima, and a site-local Hubbard control on four sites."""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
PI=math.pi


def one(N,m,q,k):
    levels=sorted(-2*math.cos((2*PI*r-2*PI*q*k/12)/N) for r in range(N))
    return sum(levels[:m])


def energies(N,n,s):
    A=2*math.sin(PI*n/N)/math.sin(PI/N)
    x=PI/(6*N)
    def d(q,k,t):
        return abs((q*k-t+6)%12-6)
    target=6 if n%2==0 else 0
    weak_target=(target+6*s)%12
    return [-A*(3*math.cos(x*d(-2,k,target))
                +2*math.cos(s*PI/N)*math.cos(x*d(3,k,weak_target))) for k in range(12)]


def selection(E):
    low=min(E)
    keys=[k for k,v in enumerate(E) if abs(v-low)<1e-9]
    rest=[v for k,v in enumerate(E) if k not in keys]
    next_value=min(rest)
    other=[k for k,v in enumerate(E) if abs(v-next_value)<1e-9]
    return keys,other,next_value-low


def hubbard_ground(N,n,k,U):
    bits=[sum(1<<p for p in comb) for comb in combinations(range(N),n)]
    sparse={b:i for i,b in enumerate(bits)}
    hop=np.zeros((len(bits),len(bits)),complex)
    for j in range(N):
        l=(j+1)%N
        phase=np.exp(2j*PI*3*k/12) if l==0 else 1
        for idx,b in enumerate(bits):
            if b&(1<<j) and not b&(1<<l):
                crossed=sum(bool(b&(1<<i)) for i in range(min(j,l)+1,max(j,l)))
                final=sparse[b^(1<<j)^(1<<l)]
                hop[final,idx]=-phase*(-1)**crossed
                hop[idx,final]=hop[final,idx].conjugate()
    hub=np.kron(hop,np.eye(len(bits)))+np.kron(np.eye(len(bits)),hop)
    hub+=np.diag([U*(a&b).bit_count() for a in bits for b in bits])
    return float(np.linalg.eigvalsh(hub)[0])+3*one(N,n,-2,k)


def run(c):
    cases={}
    count=0
    for N in range(c["scan_L_inclusive"][0],c["scan_L_inclusive"][1]+1):
        for n in range(2,N,2):
            k,next_ids,_=selection(energies(N,n,1))
            assert k==([3,9] if N==3 else [4,8])
            if N>=4:
                assert next_ids==[3,9]
            count+=1
    for N,n in c["cases"]:
        e0,e1=energies(N,n,0),energies(N,n,1)
        for s,energy in [(0,e0),(1,e1)]:
            independent=[3*one(N,n,-2,k)+one(N,n+s,3,k)+one(N,n-s,3,k) for k in range(12)]
            assert np.max(abs(np.array(independent)-energy))<1e-11
        winners,runners,gap=selection(e1)
        cost=min(e1)-min(e0)
        if N>=4:
            assert abs(cost-4*math.sin(PI*n/N)*math.tan(PI/(2*N)))<1e-12
        p=c["paired_spin_exchange"]
        comparison=cost+p["triplet_cost_over_J"]-2*p["coupling_over_J"]
        cases[f"{N},{n}"]={"S1_minima":winners,"S1_next":runners,"gap_over_J":gap,
                            "transfer_cost_over_J":cost,
                            "joint_singlet_triplet_branch_minus_reference_singlet_over_J":comparison}
    mobile={}
    m=c["mobile_local_reference"]
    for N,n in m["held_volumes"]:
        e0,e1=energies(N,n,0),energies(N,n,1)
        coupling=m["onsite_exchange_over_J"]
        orbital_gap=2*m["neutral_carrier_hopping_over_J"]*(1-math.cos(2*PI/N))
        assert orbital_gap>coupling
        err=coupling**2/(orbital_gap-coupling)
        margin=min(e1)-min(e0)+m["triplet_cost_over_J"]-2*coupling/N
        if margin<0:
            assert -margin>0 and selection(e1)[2]>err
            actual=selection(e1)[0]
        else:
            assert margin>err
            actual=selection(e0)[0]
        # A finite nearest-neighbour Laplacian independently verifies the orbital gap.
        shift=np.roll(np.eye(N),1,axis=0)
        lap=m["neutral_carrier_hopping_over_J"]*(2*np.eye(N)-shift-shift.T)
        assert abs(np.linalg.eigvalsh(lap)[1]-orbital_gap)<1e-10
        mobile[str(N)]={"orbital_gap_over_J":orbital_gap,"common_one_sided_error_over_J":err,
                        "triplet_minus_singlet_interval_over_J":[margin-err,margin],
                        "certified_exact_ground_fluxes":actual}
    h=c["hubbard_control"]
    hub={}
    for U in h["U_over_J"]:
        en=[hubbard_ground(h["L"],h["n"],k,U) for k in range(12)]
        if U==0:
            assert np.max(abs(np.array(en)-energies(h["L"],h["n"],0)))<1e-11
        win,runner,gap=selection(en)
        hub[str(U)]={"winners":win,"runners":runner,"gap_over_J":gap}
    read={}
    for k in (2,10,4,8):
        row={}
        for q in c["readout"]["charges"]:
            ph=2*PI*q*k/12
            row[str(q)]={"real_plus":(1+math.cos(ph))/2,"imag_plus":(1+math.sin(ph))/2}
        read[str(k)]=row
    return {"even_fillings_scanned":count,"two_spin_sectors":cases,
            "mobile_onsite_reference":mobile,"local_Hubbard_control":hub,
            "single_oriented_loop_control_readout":read}


def rounded(v):
    if isinstance(v,dict):
        return {k:rounded(x) for k,x in v.items()}
    if isinstance(v,list):
        return [rounded(x) for x in v]
    if isinstance(v,float):
        return float(f"{v:.10g}")
    return v


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    arg=p.parse_args()
    res=rounded(run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    out=HERE/"results.json"
    if arg.check:
        assert json.loads(out.read_text(encoding="utf-8"))==res
        print("3169 OK")
    else:
        out.write_text(json.dumps(res,indent=2)+"\n",encoding="utf-8")

