"""Signed stabilizer enumeration on the inherited 64-site periodic diamond graph."""
import argparse
from collections import Counter, deque
from itertools import combinations
import json
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
GEO=json.loads((HERE/P["state_source"]).read_text(encoding="utf-8"))
ONE=(0,0,0)


def multiply(p,q):
    x,z,t=p
    a,b,u=q
    return x^a,z^b,(t+u+2*((z&a).bit_count()%2))%4


def product(seq):
    p=ONE
    for q in seq:
        p=multiply(p,q)
    return p


def anticommutes(p,q):
    return ((p[0]&q[1]).bit_count()+(p[1]&q[0]).bit_count())%2


def commuting_rank(ops,num_edges):
    basis={}
    for p in ops:
        assert multiply(p,p)==ONE and all(not anticommutes(p,q) for q in basis.values())
        while p!=ONE:
            key=p[0]|(p[1]<<num_edges)
            assert key, "inconsistent negative stabilizer identity"
            rank=key.bit_length()-1
            if rank not in basis:
                basis[rank]=p
                break
            p=multiply(p,basis[rank])
    return len(basis)


def compute():
    source=runpy.run_path(str(HERE/P["source_graph"]))
    _,coords,edges,neighbors=source["graph"](GEO["conventional_box"])
    V,M=len(coords),len(edges)
    indices={frozenset(e):j for j,e in enumerate(edges)}
    incident=[[j for j,e in enumerate(edges) if v in e] for v in range(V)]
    B=[(0,sum(1<<j for j in ids),0) for ids in incident]
    def A(i,j):
        t=indices[frozenset([i,j])]
        z=sum(1<<e for v in (i,j) for e in incident[v] if e<t)
        return 1<<t,z,0 if edges[t]==(i,j) else 2
    Aedges=[A(i,j) for i,j in edges]
    for k,a in enumerate(Aedges):
        assert multiply(a,a)==ONE
        assert [v for v,op in enumerate(B) if anticommutes(a,op)]==sorted(edges[k])
        for e,old in enumerate(Aedges[:k]):
            assert anticommutes(a,old)==bool(set(edges[k])&set(edges[e]))
    def shortest(start,goal):
        todo=deque([[start]])
        seen={start}
        while todo:
            path=todo.popleft()
            if path[-1]==goal:
                return path
            for v in sorted(neighbors[path[-1]]-seen):
                seen.add(v)
                todo.append(path+[v])
        raise AssertionError("disconnected")
    def pauli_on_path(path):
        return product(A(i,j) for i,j in zip(path,path[1:]))
    def flux(path):
        x,z,r=pauli_on_path(path)
        return x,z,(r+len(path)-1)%4
    def hexagons(path):
        if len(path)==6:
            if path[0] in neighbors[path[-1]] and path[1]<path[-1]:
                yield path+[path[0]]
            return
        for v in sorted(neighbors[path[-1]]):
            if v>path[0] and v not in path:
                yield from hexagons(path+[v])
    faces=[flux(path) for root in range(V) for path in hexagons([root])]
    def cycle_space():
        tree=[shortest(0,v) for v in range(V)]
        for i,j in edges:
            left,right=tree[i],tree[j]
            k=0
            while k<min(len(left),len(right))-1 and left[k+1]==right[k+1]:
                k+=1
            path=left[k:]+right[k:][::-1]
            if len(path)>3:
                yield flux(path)
    fundamental=list(cycle_space())
    for h in faces:
        assert all(not anticommutes(h,s) for s in Aedges)
    face_rank=commuting_rank(faces,M)
    all_rank=commuting_rank(fundamental,M)
    joint_local=commuting_rank(B+faces,M)
    joint_all=commuting_rank(B+faces+fundamental,M)
    assert all_rank==M-V+1 and joint_all==M
    frozen=[int(c) for c in GEO["expected_final_bits_in_edge_order"]]
    q=source["charges"](frozen,edges,V)
    oldpar=[sum(frozen[e] for e in es)%2 for es in incident]
    assert oldpar==[v%2 for v in q]
    def route(terminals):
        if not terminals:
            return 0,[]
        u=terminals[0]
        choices=[]
        for v in terminals[1:]:
            path=shortest(u,v)
            other=[z for z in terminals[1:] if z!=v]
            cost,paths=route(other)
            choices.append((cost+len(path)-1,[path]+paths))
        return min(choices)
    demonstration={}
    for key,targets in [("fermionic_base",GEO["negative_nodes"]),
                         ("bosonic_base",GEO["negative_nodes"]+[d[0] for d in GEO["adjacent_positive_dimers"]])]:
        terminals=sorted(targets+[P["neutral_reference_site"]])
        length,paths=route(terminals)
        combined=product(pauli_on_path(p) for p in paths)
        assert [v for v,s in enumerate(B) if anticommutes(combined,s)]==terminals
        assert all(not anticommutes(combined,s) for s in faces)
        demonstration[key]={"occupied_neutral_endpoints":terminals,"minimum_number_one_edge_pulses":length,
                           "paths":paths,"final_energy_before_binding_units_gap":len(terminals)}
    o=P["comparison_star_center"]
    relative=[]
    for j,k,l in combinations(sorted(neighbors[o]),3):
        moves=[A(j,o),A(o,k),A(l,o)]
        h1=product(moves)
        h2=product(moves[::-1])
        assert h1[:2]==h2[:2] and (h1[2]-h2[2])%4==2
        bare=[(a[0],0,a[2]) for a in moves]
        assert product(bare)==product(bare[::-1])
        relative.append([j,k,l,-1])
    def binding(sites):
        return min((P["vertex_gap"]*n-P["source_binding_energy"]*min(n,sites),n)
                   for n in range(0,V+1,2))
    return {"round":3206,"diamond_vertices":V,"neutral_edge_qubits":M,
            "dressed_hop_pauli_weights":dict(sorted(Counter((x|z).bit_count() for x,z,r in Aedges).items())),
            "local_hexagon_count":len(faces),"local_hexagon_rank":face_rank,
            "closed_cycle_rank":all_rank,"vacuum_local_joint_rank":joint_local,
            "torus_unfixed_global_binary_labels_when_B_all_positive":M-joint_local,
            "vacuum_with_all_cycle_sectors_specified_rank":joint_all,
            "old_arrow_odd_sites":[v for v,p in enumerate(oldpar) if p],
            "explicit_pair_preparations":demonstration,"all_star_triples_at_zero":relative,
            "bright_port_dressed":0,"bright_port_bare_unconditioned_X_hops":1,
            "binding_for_three_occupied_color_markers":{"ground_energy_units_gap":binding(3)[0],
                "minimum_energy_total_neutral_endpoints":binding(3)[1],"compensator_site_multiplicity":V-3}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=json.dumps(compute(),indent=2,ensure_ascii=False)+"\n"
    target=HERE/"results.json"
    if args.check:
        assert payload==target.read_text(encoding="utf-8")
        print("3206 OK: independent neutral graph, finite 3D stabilizers, shortest resource strings and signed exchange.")
    else:
        target.write_text(payload,encoding="utf-8")

