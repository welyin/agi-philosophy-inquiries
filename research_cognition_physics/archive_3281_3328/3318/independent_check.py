"""Finite Hilbert-space response with all five quintet states and both species."""

import argparse
import itertools
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
GAPS=(1.,2.)
U=np.array([1.,.5])
JC=4/9
KAPPA=.25


def occupation_data(n):
    occ=[tuple(row.count(i) for i in range(6)) for row in itertools.combinations_with_replacement(range(6),n)]
    lookup={v:i for i,v in enumerate(occ)}
    masks=[sum((v[a+1]%2)<<a for a in range(5)) for v in occ]
    moves={}
    for i,v in enumerate(occ):
        for a in range(5):
            entries=[]
            for x,y in ((0,a+1),(a+1,0)):
                if v[x]:
                    new=list(v)
                    new[x]-=1
                    new[y]+=1
                    entries.append((lookup[tuple(new)],math.sqrt(v[x]*(1+v[y])/n)))
            moves[i,a]=entries
    return occ,masks,moves


def cluster(n,cells):
    occ,local_masks,moves=occupation_data(n)
    sectors={}
    for state in itertools.product(range(len(occ)),repeat=2*cells):
        mask=0
        for val in state:
            mask^=local_masks[val]
        sectors.setdefault(mask,[]).append(state)
    indices={mask:{s:i for i,s in enumerate(states)} for mask,states in sectors.items()}
    if cells==1:
        exchange=np.array([[JC]])
    else:
        # Two periodic sites in x, with transverse periods one: k=0,pi.
        exchange=np.array([[JC-2*KAPPA,2*KAPPA],[2*KAPPA,JC-2*KAPPA]])

    def probe(mask,a,group):
        target=mask^(1<<a)
        index=indices.get(target,{})
        out=np.zeros((len(index),len(sectors[mask])))
        for col,state in enumerate(sectors[mask]):
            for new,amplitude in moves[state[group],a]:
                final=state[:group]+(new,)+state[group+1:]
                out[index[final],col]=amplitude
        return out

    @lru_cache(maxsize=None)
    def H(mask):
        energies=[sum((n-occ[val][0])*GAPS[g%2] for g,val in enumerate(state)) for state in sectors[mask]]
        h=np.diag(np.asarray(energies,dtype=float))
        for a in range(5):
            qs=[sum(U[s]*probe(mask,a,2*j+s) for s in range(2)) for j in range(cells)]
            for j,k in itertools.product(range(cells),repeat=2):
                h-=.5*exchange[j,k]*(qs[j].T@qs[k])
        return h

    e,v=np.linalg.eigh(H(0))
    gs_energy,gs=e[0],v[:,0]
    # Axis permutations relate all simultaneous reflection parities of the same weight.
    other=[]
    for weight in range(1,6):
        mask=(1<<weight)-1
        if mask in sectors:
            other.append(np.linalg.eigvalsh(H(mask))[0])
    assert min(other)>gs_energy+1e-8 and e[1]>gs_energy+1e-8
    e1,v1=np.linalg.eigh(H(1))
    gap=e1-gs_energy
    rows=[]
    for k in range(cells):
        sign=[(-1)**(k*j)/math.sqrt(cells) for j in range(cells)]
        amp=np.array([v1.T@sum(sign[j]*probe(0,0,2*j+s) for j in range(cells))@gs for s in range(2)])
        bright,dark=U@amp,np.array([1.,-4.])@amp
        visible=np.where(bright**2>1e-12)[0]
        lowest=gap[visible[0]]
        first=np.abs(gap-lowest)<1e-10
        chi=2*np.sum(bright**2/gap)
        if cells==1:
            # Independent static source calculation in the closed even/odd parity pair.
            o=U[0]*probe(0,0,0)+U[1]*probe(0,0,1)
            step=1e-4
            tilted=np.block([[H(0),-step*o.T],[-step*o,H(1)]])
            curvature=2*(gs_energy-np.linalg.eigvalsh(tilted)[0])/step**2
            assert abs(curvature/chi-1)<2e-5
        rows.append({"k_over_pi":k,"lowest_bright_gap":lowest,
                     "lowest_bright_weight":np.sum(bright[first]**2),
                     "lowest_dark_port_weight":np.sum(dark[first]**2),
                     "static_bright_susceptibility":chi,
                     "static_dark_susceptibility":2*np.sum(dark**2/gap),
                     "fraction_static_bright_from_lowest":2*np.sum(bright[first]**2)/(lowest*chi)})
    return {"n_copies_per_species_per_cell":n,"cells":cells,"symmetric_basis_dimension":len(occ)**(2*cells),
            "ground_energy":gs_energy,"channels":rows}


def calculate():
    results=[cluster(n,1) for n in (1,2,3)]
    results.append(cluster(1,2))
    gaps=[r["channels"][0]["lowest_bright_gap"] for r in results[:3]]
    assert gaps[0]>gaps[1]>gaps[2]>0
    large_pi_G=1/(4*KAPPA)
    last=results[-1]["channels"]
    assert last[0]["lowest_bright_gap"]<last[1]["lowest_bright_gap"]
    return {"gaps":list(GAPS),"weights":U.tolist(),"Jc":JC,"gradient_coefficient":KAPPA,
            "infinite_copy_static_chi_Q_at_pi":large_pi_G,"clusters":results}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return 0. if abs(x)<1e-13 else float(f"{x:.9g}")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    report=rounded(calculate())
    out=HERE/"independent_results.json"
    if args.check:
        assert report==json.loads(out.read_text(encoding="utf-8"))
        print("3318 finite six-state spectra and static-source checks passed")
    else:
        out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
