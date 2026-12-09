"""Synthesize signed exchange only with actual flippable rings of the 3202 component."""
import argparse
from collections import deque
from itertools import combinations
import json
from pathlib import Path
import runpy
import numpy as np

HERE=Path(__file__).resolve().parent


def calculate():
    old=runpy.run_path(str(HERE/"../3202/check.py"))
    data=old["packet"]
    na,coords,edges,ngb=data.graph(data.INPUT["conventional_box"])
    lookup={tuple(sorted(e)):i for i,e in enumerate(edges)}
    cs=old["local_cycles"](na,ngb,lookup)
    opening=sum(1<<i for i in old["INPUT"]["opening_exchange"])
    seed=sum(int(b)<<i for i,b in enumerate(data.INPUT["expected_final_bits_in_edge_order"]))^opening
    def flippable(w,h):
        _,mask,half=cs[h]
        return w&mask in (half,mask^half)
    seen={seed}
    fresh={seed}
    while fresh:
        fresh={w^m for w in fresh for h,(_,m,_) in enumerate(cs) if flippable(w,h)}-seen
        seen.update(fresh)
    states=sorted(seen)
    ix={v:i for i,v in enumerate(states)}
    n=len(states)
    assert n==64
    Q0=data.charges([(seed>>i)&1 for i in range(128)],edges,len(coords))
    assert all(data.charges([(w>>i)&1 for i in range(128)],edges,len(coords))==Q0 for w in states)
    rings=[1,105,117,127]
    assert list(cs[1][0])==old["INPUT"]["material_hexagon"]
    assert all(flippable(seed,h) for h in rings)
    assert all(cs[a][1]&cs[b][1]==0 for a,b in combinations(rings,2))
    cube=[seed]
    for h in rings:
        cube+=[w^cs[h][1] for w in cube]
    embed=np.eye(n,dtype=complex)[:,[ix[v] for v in cube]]
    mats={}
    eye=np.eye(n,dtype=complex)
    for h in rings+[21,64,100]:
        m=cs[h][1]
        mat=np.zeros_like(eye)
        for i,w in enumerate(states):
            if flippable(w,h):
                mat[ix[w^m],i]=1
        assert np.array_equal(mat,mat.T)
        mats[h]=mat
    def pulse(h,t):
        f=mats[h]
        return eye+(np.cos(t)-1)*(f@f)-1j*np.sin(t)*f
    X=[mats[h] for h in rings]
    Z=[]
    for h in rings:
        marker=(cs[h][1]&-cs[h][1]).bit_length()-1
        Z.append(np.diag([1-2*(((v^seed)>>marker)&1) for v in states]))
    def rot_z(j,t):
        return np.cos(t)*eye-1j*np.sin(t)*Z[j]
    H=[1j*rot_z(j,np.pi/4)@pulse(h,np.pi/4)@rot_z(j,np.pi/4) for j,h in enumerate(rings)]
    links=[(0,1,21),(2,3,64),(0,3,100)]
    native={}
    rows=[]
    for a,b,h in links:
        pred=[int(flippable(w,h)) for w in cube]
        assert pred==[int(not (k>>a&1) and (k>>b&1)) for k in range(16)]
        key=frozenset([a,b])
        native[key]=Z[b]@pulse(h,np.pi)
        rows.append({"helper_ring":h,"logical_zero_one_pair":[rings[a],rings[b]],"flippable_indices":[i for i,x in enumerate(pred) if x]})
    def cz(i,j):
        todo=deque([[i]])
        while todo:
            path=todo.popleft()
            if path[-1]==j:
                break
            for node in range(4):
                if node not in path and frozenset([node,path[-1]]) in native:
                    todo.append(path+[node])
        route=eye
        for a,b in zip(path[:-2],path[1:-1]):
            link=native[frozenset([a,b])]
            ab=H[b]@link@H[b]
            ba=H[a]@link@H[a]
            route=ab@ba@ab@route
        gate=route.conj().T@native[frozenset(path[-2:])]@route
        expected=np.diag([(-1)**((k>>i&1)*(k>>j&1)) for k in range(16)])
        assert np.max(abs(gate@embed-embed@expected))<2e-12
        return gate,6*(len(path)-2)+1
    active=[1,3,2]
    actions=[]
    dressed_counts=[]
    for j,node in enumerate(active):
        d=eye
        count=0
        for control in active[:j]:
            gate,cost=cz(control,node)
            d=gate@d
            count+=cost
        theta=0.37
        act=d.conj().T@pulse(rings[node],theta)@d
        logical=np.zeros((16,16))
        for k in range(16):
            sig=(-1)**sum((k>>c)&1 for c in active[:j])
            logical[k^(1<<node),k]=sig
        expect=np.cos(theta)*np.eye(16)-1j*np.sin(theta)*logical
        assert np.max(abs(act@embed-embed@expect))<2e-12
        actions.append(d.conj().T@pulse(rings[node],np.pi/2)@d)
        dressed_counts.append(2*count)
    p,q,r=actions
    left=r@q@p@embed
    right=p@q@r@embed
    assert np.max(abs(left+right))<3e-12
    start=(1<<active[0])|(1<<active[2])
    end=(1<<active[1])
    channel=embed[:,[end,end|1]].conj().T@left[:,[start,start|1]]
    trace=np.trace(channel)
    bell=abs(trace/2)**2
    assert abs(bell-1)<1e-12
    return {"round":3209,"source_component":n,"fixed_Q_all_reachable":True,
            "independent_ring_indices_zero_based":rings,"physical_ring_edges":[[i for i in range(128) if cs[h][1]>>i&1] for h in rings],
            "signed_exchange_ring_order":[rings[i] for i in active],"preserved_qubit_ring":rings[0],
            "real_gate_windows":rows,"native_CZ_counts_in_each_dressed_finite_rotation":dressed_counts,
            "finite_angle_verified":theta,"code_dimension":len(cube),"max_exchange_anticommutation_residual_rounded":round(float(np.max(abs(left+right))),12),
            "unknown_spectator_Bell_fidelity":round(float(bell),11),
            "coherent_bright_port":round(float(np.linalg.norm((left[:,start]+right[:,start])/2)**2),12),
            "calibrated_example_min_visibility":0.9,"bright_upper_with_phase_within_pointtwo":round(float(.5-.45*np.cos(.2)),9),
            "uniform_old_first_neighbor_count":sum(flippable(seed,h) for h in range(len(cs))),
            "unselected_first_neighbor_index":[h for h in range(len(cs)) if flippable(seed,h) and h not in rings]}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    opt=p.parse_args()
    txt=json.dumps(calculate(),indent=2)+"\n"
    file=HERE/"independent_results.json"
    if opt.check:
        assert file.read_text(encoding="utf-8")==txt
        print("3209 independent OK: conditional ring phases/finite-angle signed star using original physical arrows")
    else:
        file.write_text(txt,encoding="utf-8")

