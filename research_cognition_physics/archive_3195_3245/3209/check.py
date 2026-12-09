"""Count all arrow states at specified vertex divergences; no Hamiltonian fit."""

import argparse
from itertools import combinations
from pathlib import Path
import json
import math
import random
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
OLD=runpy.run_path(str(HERE.parent/"3199"/"check.py"))
INPUT=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
NA,COORD,EDGES,_=OLD["graph"](INPUT["box"])
STARS=[{i for i,e in enumerate(EDGES) if v in e} for v in range(len(COORD))]


def reduce(q):
    sets=[s.copy() for s in STARS]
    required=[2+(charge if v<NA else -charge) for v,charge in enumerate(q)]
    pins={}
    while True:
        choices=[(v,int(required[v]>0)) for v,star in enumerate(sets)
                 if star and required[v] in (0,len(star))]
        if not choices:
            break
        for v,value in choices:
            for i in list(sets[v]):
                pins[i]=value
                for x in EDGES[i]:
                    sets[x].remove(i)
                    required[x]-=value
        assert all(0<=n<=len(star) for n,star in zip(required,sets))
    return [(v,star,required[v]) for v,star in enumerate(sets) if star],pins


def all_sectors():
    source=json.loads((HERE/INPUT["parent_arrows"]).read_text(encoding="utf-8"))
    original=list(map(int,source["expected_final_bits_in_edge_order"]))
    second=original.copy()
    i,j=INPUT["second_source_swap"]
    second[i],second[j]=second[j],second[i]
    return {"3199":OLD["charges"](original,EDGES,len(COORD)),
            "3202":OLD["charges"](second,EDGES,len(COORD))}


def column_plan(factors,seed,side=0):
    rng=random.Random(seed)
    row={v:set(edge) for v,edge,_ in factors if (v>=NA)==bool(side)}
    col={v:(len(edge),req) for v,edge,req in factors if (v>=NA)!=bool(side)}
    nb={v:[set(EDGES[e]).difference([v]).pop() for e in edge] for v,edge in row.items()}
    filled={v:0 for v in col}
    order=[]
    widths=[]
    while row:
        options=[]
        for v in row:
            d=filled.copy()
            for b in nb[v]:d[b]+=1
            product_bound=math.prod(1+min(t,n-t,d[b],n-d[b]) for b,(n,t) in col.items())
            options.append((product_bound,rng.random(),v))
        width,_,v=min(options)
        for b in nb[v]:filled[b]+=1
        order.append(v)
        widths.append(width)
        del row[v]
    return order,widths


def count(q,seed,side):
    factors,pins=reduce(q)
    order,widths=column_plan(factors,seed,side)
    rows={v:(edge,req) for v,edge,req in factors if (v>=NA)==bool(side)}
    cols={v:(len(edge),req) for v,edge,req in factors if (v>=NA)!=bool(side)}
    keys=sorted(cols)
    n=np.array([cols[v][0] for v in keys])
    d=np.array([cols[v][1] for v in keys])
    index={v:i for i,v in enumerate(keys)}
    processed=np.zeros(len(cols),dtype=int)
    lo=hi=processed.copy()
    array=np.ones([1]*len(cols),dtype=np.uint64)
    for v in order:
        edges,required=rows[v]
        neighbors=[index[next(x for x in EDGES[e] if x!=v)] for e in sorted(edges)]
        processed[neighbors]+=1
        nlo=np.maximum(0,d-(n-processed))
        nhi=np.minimum(d,processed)
        updated=np.zeros(nhi-nlo+1,dtype=np.uint64)
        for subset in combinations(neighbors,required):
            delta=np.zeros(len(cols),dtype=int)
            delta[list(subset)]=1
            start=np.maximum(nlo,lo+delta)
            end=np.minimum(nhi,hi+delta)+1
            if np.all(end>start):
                read=tuple(slice(a,b) for a,b in zip(start-lo-delta,end-lo-delta))
                write=tuple(slice(a,b) for a,b in zip(start-nlo,end-nlo))
                updated[write]+=array[read]
        array=updated
        lo,hi=nlo,nhi
    assert array.size==1
    return int(array.item()),max(widths)


class Forest:
    def __init__(self):
        self.parent=list(range(len(COORD)))

    def root(self,x):
        while x!=self.parent[x]:
            x=self.parent[x]
        return x

    def join(self,a,b):
        a,b=self.root(a),self.root(b)
        if a==b:
            return False
        self.parent[b]=a
        return True


def leaf_tree():
    forest=Forest()
    unused=set(range(NA))
    tree=[]
    while unused:
        def components(v):
            return len({forest.root(EDGES[e][1]) for e in STARS[v]})
        a=min(unused,key=lambda v:(-components(v),v))
        unused.remove(a)
        for e in sorted(STARS[a]):
            if forest.join(*EDGES[e]):
                tree.append(e)
    assert len(tree)==len(COORD)-1
    leaves=[v for v in range(NA) if len(STARS[v].intersection(tree))==1]
    cycle_rank=len(EDGES)-len(tree)
    upper=(1<<(cycle_rank-3*len(leaves)))*6**len(leaves)
    return {"tree_edges":tree,"A_leaves":leaves,"cycle_rank":cycle_rank,
            "any_fixed_site_Q_dimension_upper_bound":upper}


def rank_certificate(factors):
    forest=Forest()
    edges=set.union(*(star for _,star,_ in factors))
    forest_edges=sum(forest.join(*EDGES[e]) for e in sorted(edges))
    return len(edges)-forest_edges


def compute():
    assert len(COORD)==INPUT["fermion_sites"]
    target=1<<(len(COORD)-1)
    populations={str(n):math.comb(len(COORD),n) for n in (0,2,4,6,8)}
    whole={}
    charge_vectors=all_sectors()
    tree=leaf_tree()
    assert tree["any_fixed_site_Q_dimension_upper_bound"]<target
    for name,(seed_a,seed_b) in INPUT["A_B_order_seeds"].items():
        q=charge_vectors[name]
        factors,pins=reduce(q)
        rank=rank_certificate(factors)
        total,peak_a=count(q,seed_a,0)
        reverse,peak_b=count(q,seed_b,1)
        complement,_=count([-value for value in q],seed_a,0)
        assert 0<total==reverse==complement and total<=1<<rank and rank<64
        record=1<<INPUT["coherent_old_record_qubits"]
        whole[name]={
            "nonzero_Q":{str(i):a for i,a in enumerate(q) if a},
            "pinned_arrow_count":len(pins),"remaining_edges":len(EDGES)-len(pins),
            "remaining_nonisolated_vertices":len(factors),"remaining_cycle_rank":rank,
            "A_count":total,"B_count":reverse,"arrow_reversal_count":complement,
            "peak_uint64_entries_A_B":[peak_a,peak_b],
            "unstructured_qubit_capacity":total.bit_length()-1,
            "minimum_added_qubits_for_full_even_space":(target-1).bit_length()-(total.bit_length()-1),
            "necessary_dimension_for_separate_old_qubit_and_all_n6":record*populations["6"],
            "all_n8_maximally_entangled_fidelity_upper":round(total/populations["8"],10),
            "full_even_maximally_entangled_fidelity_upper":round(total/target,16)}
    coarse_region={0,32,1}
    a,b=(charge_vectors[key] for key in ("3199","3202"))
    assert sum(a[v] for v in coarse_region)==sum(b[v] for v in coarse_region)==3
    assert all(a[i]==b[i] for i in range(len(a)) if i not in coarse_region)
    return {"round":3209,"input_fermion_sites":len(COORD),"arrow_count":len(EDGES),
            "required_even_dimension":target,"particle_number_dimensions":populations,
            "all_even_up_to_six_dimension":sum(populations[str(n)] for n in (0,2,4,6)),
            "two_fixed_charge_sectors":whole,"arbitrary_fixed_Q_tree_certificate":tree,
            "coarse_positive_cluster":sorted(coarse_region),
            "two_sector_lower_bound_with_coarse_positive_cluster":sum(v["A_count"] for v in whole.values())}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    results=compute()
    path=HERE/"results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8"))==results
    else:
        path.write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("3209 OK", [r["A_count"] for r in results["two_fixed_charge_sectors"].values()])
