"""Integer plaquette rows give an explicit triangular certificate at both sizes."""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def move(n,axis,amount,L):
    return tuple((s+(amount if j==axis else 0)) % L for j,s in enumerate(n))


def plaquette(n,i,j,L):
    return [(n,i,1),(move(n,i,1,L),j,1),(move(n,j,1,L),i,-1),(n,j,-1)]


def gauss_row(m,boundary,L):
    result={}
    for site,source,sign in boundary:
        for output in range(3):
            coefficient=sign*(int(site==m)-int(move(site,output,1,L)==m))
            key=(site,output,source)
            result[key]=result.get(key,0)+coefficient
    return {k:v for k,v in result.items() if v}


def prove_constraints(L):
    off_diagonal=local_diagonal=tree=0
    for site in product(range(L),repeat=3):
        for i,k in product(range(3),repeat=2):
            if i==k:
                continue
            h=3-i-k
            m=move(site,i,1,L)
            edge_test=plaquette(move(site,h,-1,L), k,h,L)
            row=gauss_row(m,edge_test,L)
            assert row=={(site,i,k):1}
            off_diagonal+=1
        for j in (1,2):
            local=gauss_row(site,plaquette(site,0,j,L),L)
            diagonal={k:v for k,v in local.items() if k[1]==k[2]}
            assert diagonal=={(site,0,0):1,(site,j,j):-1}
            local_diagonal+=1
        if any(site):
            i=next(k for k,x in enumerate(site) if x)
            j=(i+1)%3
            predecessor=move(site,i,-1,L)
            carrier=gauss_row(site,plaquette(predecessor,i,j,L),L)
            values={}
            for (n,p,q),v in carrier.items():
                if p==q:
                    values[n]=values.get(n,0)+v
            assert values=={site:1,predecessor:-1}
            tree+=1
    verified=off_diagonal+local_diagonal+tree
    assert verified==9*L**3-1
    return {"off_diagonal_scalar_equations":off_diagonal,
            "same_site_diagonal_equations":local_diagonal,
            "spanning_tree_equalities":tree,"independent_rank":verified}


def corrected_carriers(L,slab):
    n=np.indices((L,L,L))
    scale=L**(-1.5)
    sx,sy=scale*(-1.)**(n[1]+n[2]),scale*(-1.)**(n[0]+n[2])
    parity=scale*(-1.)**n.sum(axis=0)
    mask=(n[slab]%2).astype(bool)
    output=np.stack([sx*(~mask),sy*mask,np.zeros_like(sx)])
    def divergence(flux):
        return sum(flux[i]-np.roll(flux[i],1,axis=i) for i in range(3))
    charge=divergence(output)
    np.testing.assert_allclose(charge,parity if slab==0 else 0.,atol=1e-15)
    adjoint=np.stack([parity-np.roll(parity,-1,axis=i) for i in range(3)])
    np.testing.assert_allclose(np.sum(adjoint**2),12)
    dual=np.vdot(parity,charge).real
    correction=adjoint*dual/12
    corrected=output-correction
    np.testing.assert_allclose(divergence(corrected),0.,atol=1e-15)
    np.testing.assert_allclose(corrected.mean(axis=(1,2,3)),0.,atol=1e-15)
    return {"charge_meter":float(dual),"unit_source_flux_norm_squared":float(np.sum(output**2)),
            "minimal_squared_correction":float(np.sum(correction**2)),
            "remaining_transverse_squared_norm":float(np.sum(corrected**2))}


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    original=json.loads((HERE/cfg["network"]).read_text(encoding="utf8"))
    return {str(L):{"plaquette_certificate":prove_constraints(L),
                    "odd_x":corrected_carriers(L,0),"odd_z":corrected_carriers(L,2)}
            for L in (original["cells_per_axis"],cfg["also_check_size"])}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-14)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        compare(result,json.loads((HERE/"independent_results.json").read_text(encoding="utf8")))
        print("3704 elementary plaquette, spanning tree and Gauss dual certificates checked")
    else:
        print(json.dumps(result,indent=2))
