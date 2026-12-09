"""Two real flippable hexagons, cyclic local phase and located-arrow loss."""

import argparse
from collections import defaultdict, deque
from itertools import combinations, product
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
OLD = runpy.run_path(str(HERE.parent/"3199"/"check.py"))
OUT = HERE/"independent_results.json"
FIRST = [0,5,7,72,73,3]


def flippable_cycles(coords, edges, bits):
    adj = defaultdict(list)
    for i,(a,b) in enumerate(edges):
        adj[a].append((b,i))
        adj[b].append((a,i))
    found = {}
    def walk(start, current, visited, path, disp):
        for v,i in adj[current]:
            if path and bits[path[-1]] == bits[i]:
                continue
            d = tuple((coords[v][k]-coords[current][k]+4)%8-4 for k in range(3))
            moved = tuple(d[k]+disp[k] for k in range(3))
            ext = path+[i]
            if v == start and len(ext)==6 and moved==(0,0,0):
                key = tuple(sorted(ext))
                if key not in found:
                    found[key] = ext
            elif v not in visited and len(ext)<6:
                walk(start,v,visited|{v},ext,moved)
    for start in range(len(coords)):
        walk(start,start,{start},[],(0,0,0))
    return found


def setup():
    _,coords,edges,_ = OLD["graph"]([2,2,2])
    bits = list(map(int,OLD["INPUT"]["expected_final_bits_in_edge_order"]))
    bits[0],bits[5] = bits[5],bits[0]
    q = OLD["charges"](bits,edges,len(coords))
    rings = flippable_cycles(coords,edges,bits)
    assert tuple(sorted(FIRST)) in rings
    disjoint = [r for r in rings.values() if not set(r).intersection(FIRST)]
    neighbors = {i:[j for j,e in enumerate(edges) if j!=i and set(p)&set(e)] for i,p in enumerate(edges)}
    # Bring one arrow next to the other using addressed adjacent spin exchanges.
    # The arrows strictly inside the bus have fixed bits on all four codewords.
    candidates = []
    for ring in disjoint:
        for i,j in product(FIRST,ring):
            queue=deque([[i]])
            while queue:
                path=queue.popleft()
                if path[-1]==j:
                    break
                if len(path)>3:
                    continue
                for nxt in neighbors[path[-1]]:
                    if nxt not in path and (nxt==j or nxt not in FIRST+ring):
                        queue.append(path+[nxt])
            if path[-1]!=j:
                continue
            costs = []
            for h,k in product(range(2),repeat=2):
                row=bits.copy()
                for flip,loop in [(h,FIRST),(k,ring)]:
                    if flip:
                        for e in loop:
                            row[e]^=1
                for l,r in zip(path[:-2],path[1:-1]):
                    row[l],row[r]=row[r],row[l]
                a,b=path[-2:]
                if row[a]!=row[b]:
                    before=OLD["energy"](OLD["charges"](row,edges,64))
                    row[a],row[b]=row[b],row[a]
                    costs.append(OLD["energy"](OLD["charges"](row,edges,64))-before)
            if costs==[1.,1.]:
                candidates.append((len(path),path,ring))
    _,path,ring=min(candidates)
    i,j=path[-2:]
    v=(set(edges[i])&set(edges[j])).pop()
    a,b=(set(edges[k]).difference([v]).pop() for k in [i,j])
    energies = []
    code = []
    for h,k in product(range(2),repeat=2):
        trial = bits.copy()
        for flip,loop in [(h,FIRST),(k,ring)]:
            if flip:
                for l in loop:
                    trial[l] ^= 1
        assert OLD["charges"](trial,edges,64)==q and sum(trial)==sum(bits)
        code.append(trial.copy())
        for l,r in zip(path[:-2],path[1:-1]):
            trial[l],trial[r]=trial[r],trial[l]
        energy0 = OLD["energy"](OLD["charges"](trial,edges,64))
        may_swap = trial[i]!=trial[j]
        trial[i],trial[j] = trial[j],trial[i]
        cost = OLD["energy"](OLD["charges"](trial,edges,64))-energy0
        energies.append([int(may_swap),cost])
    local_phases=[]
    for loop in [FIRST,ring]:
        options=[]
        for li in loop:
            for si in neighbors[li]:
                if si in FIRST+ring:
                    continue
                shifts=[]
                for row in code:
                    if row[li]!=row[si]:
                        y=row.copy()
                        y[li],y[si]=y[si],y[li]
                        shifts.append(OLD["energy"](OLD["charges"](y,edges,64))-OLD["energy"](q))
                if shifts==[1.,1.]:
                    options.append([li,si])
        local_phases.append(min(options))
    return bits,edges,q,code,{"first":FIRST,"second":ring,"num_flippable":len(rings),
        "num_disjoint":len(disjoint),"shared_vertex_after_routing":v,"contact":[i,j],
        "route":path,"bus_bits":[bits[z] for z in path[1:-1]],"other_ends":[a,b],
        "activation_and_cost":energies,"selective_single_loop_S_contacts":local_phases}


def evidence():
    _,_,_,code,graph_data = setup()
    logical_labels = np.array([(0,0),(0,1),(1,0),(1,1)])
    # Columns are the physical encoded states |++> and |-->, in orientation basis.
    iso = np.stack([np.ones(4),(-1.)**logical_labels.sum(axis=1)],axis=1)/2
    assert np.allclose(iso.T @ iso,np.eye(2))
    def environment(seen):
        # Full complement condition: test all diagonal AND off-diagonal environment ops.
        labels = [tuple(row[l] for l in seen) for row in code]
        keep = sorted(set(range(len(code[0])))-set(seen))
        remaining = [tuple(row[l] for l in keep) for row in code]
        residual = 0.
        for a,b in product(set(labels),repeat=2):
            kernel = np.array([[float(labels[i]==a and labels[j]==b and remaining[i]==remaining[j])
                      for j in range(4)] for i in range(4)])
            check = iso.T @ kernel @ iso
            residual=max(residual,np.linalg.norm(check-np.trace(check)*np.eye(2)/2,ord=2))
        return float(residual)
    first,second=graph_data["first"],graph_data["second"]
    all_one=[environment([l]) for l in first+second]
    assert max(all_one)<1e-12
    max_five=environment(first[:5])
    mixed=environment([first[0], second[0]])
    full=environment(first)
    assert max_five<1e-12 and mixed>.1 and full>.1
    active=np.array([a for a,_ in graph_data["activation_and_cost"]],bool)
    costs=[c for (a,c) in graph_data["activation_and_cost"] if a]
    assert costs==[1.,1.]
    h=np.array([[0,math.sqrt(3)/2],[math.sqrt(3)/2,1.]])
    eig,u=np.linalg.eigh(h)
    cyc=(u*np.exp(-1j*math.pi*eig))@u.T
    assert np.allclose(cyc,1j*np.eye(2))
    phases=np.where(active,1j,1.)
    invariant=phases[0]*phases[3]/(phases[1]*phases[2])
    assert abs(invariant+1)<1e-12
    return {"graph":graph_data,"pulse_t_over_Jzz":math.sqrt(3)/2,
            "return_time_hbar_over_Jzz":math.pi,"two_qubit_phase_invariant":-1,
            "knill_laflamme_residual":{"worst_one_edge":max(all_one),"five_same_loop":max_five,
                                      "one_each_loop":mixed,"entire_first_loop":full}}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    res=evidence()
    if ap.parse_args().check:
        assert res==json.loads(OUT.read_text(encoding="utf-8"))
        print("3202 independent check passed")
    else:
        OUT.write_text(json.dumps(res,indent=2)+"\n",encoding="utf-8")
