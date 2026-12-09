"""Track saturated physical charges by the constituent arrow transfers on the 3199 box."""
from itertools import combinations, permutations, product
from pathlib import Path
import argparse
import json
import math
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
ORIG = runpy.run_path(str(HERE.parent/"3199"/"check.py"))
RAW = ORIG["INPUT"]
NA, COORD, EDGES, NB = ORIG["graph"](RAW["conventional_box"])
START = sum(int(b)<<i for i,b in enumerate(RAW["expected_final_bits_in_edge_order"]))
PAIR = {e:i for i,e in enumerate(EDGES)}
INP = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
SHARED = {(i,j):next(iter(NB[i]&NB[j])) for i in range(NA) for j in range(NA)
          if i!=j and NB[i]&NB[j]}


def charge(bits):
    return ORIG["charges"]([(bits>>i)&1 for i in range(len(EDGES))],EDGES,len(COORD))


def directed(i,j):
    b = SHARED[i,j]
    return PAIR[i,b], PAIR[j,b]


def swap(bits,links):
    for i,j in links:
        if ((bits>>i)&1,(bits>>j)&1)!=(1,0):
            return None
        bits ^= (1<<i)|(1<<j)
    return bits


def paths(bits,u,v,ban,limit):
    def grow(nodes,steps):
        x=nodes[-1]
        if x==v:
            yield tuple(steps)
            return
        if len(steps)>=limit:return
        for y in range(NA):
            if y in nodes or (y in ban and y!=v) or (x,y) not in SHARED:continue
            i,j=directed(x,y)
            if (bits>>i)&1 and not (bits>>j)&1:
                yield from grow(nodes+[y],steps+[(i,j)])
    return list(grow([u],[]))


def routes(bits,u,v,ban,limit):
    paths_list=paths(bits,u,v,ban,limit)
    result=[]
    for p,r in combinations(paths_list,2):
        sg=p+r
        if len({e for x in sg for e in x})==2*len(sg):
            result.append(sg)
    return sorted(result,key=lambda s:(len(s),s))


def real_y(limit):
    q=charge(START)
    a,c=3,6
    best=None
    for o in range(NA):
        if q[o] or (a,o) not in SHARED or (c,o) not in SHARED:continue
        empty=START&~sum(1<<i for i,(u,v) in enumerate(EDGES) if u==o)
        for b in range(NA):
            if q[b] or (o,b) not in SHARED:continue
            banned={i for i in range(NA) if q[i]}|{o,b}
            arms=[routes(START,o,a,banned,limit),routes(empty,b,o,banned,limit),
                  routes(START,o,c,banned,limit)]
            for sg in product(*arms):
                cost=sum(map(len,sg))
                if best is not None and cost>=best[0]:continue
                ends=[]
                for order in [(0,1,2),(2,1,0)]:
                    bits=START
                    for index in order:
                        bits=swap(bits,sg[index])
                        if bits is None:break
                    ends.append(bits)
                if ends[0] is not None and ends[0]==ends[1]:
                    best=(cost,(a,o,b,c),sg)
    return best


def arrow_mask(cycle):
    lookup={tuple(sorted(e)):i for i,e in enumerate(EDGES)}
    ids=[lookup[tuple(sorted((a,b)))] for a,b in zip(cycle,cycle[1:]+cycle[:1])]
    bits=[START>>i&1 for i in ids]
    assert bits==[0,1]*3 or bits==[1,0]*3
    return sum(1<<i for i in ids)


def matching_count(links):
    left, right=zip(*links)
    return sum(all(set(EDGES[i])&set(EDGES[j]) for i,j in zip(left,r))
               for r in permutations(right))


def bare_energy(bits):
    return sum(q*q for q in charge(bits))//2


def shortest_details(links):
    ends=swap(START,links)
    assert ends is not None and matching_count(links)==1
    denoms=[]
    for order in permutations(links):
        state=START
        row=[]
        for gate in order[:-1]:
            state=swap(state,[gate])
            row.append(bare_energy(state)-bare_energy(START))
        denoms.append(row)
    perturbative=sum(1/(a*b) for a,b in denoms)
    states=[START]
    for i,j in links:
        states += [s^(1<<i)^(1<<j) for s in states]
    assert states[-1]==ends and len(set(states))==8
    offsets=[bare_energy(s)-bare_energy(START) for s in states]
    readings=[]
    for g in [.05,.1]:
        h=np.diag(np.asarray(offsets,float))
        for k in range(8):
            for bit in [1,2,4]:
                h[k,k^bit]=g
        eigen,vec=np.linalg.eigh(h)
        time=math.pi/(2*abs(perturbative)*g**3)
        transferred=vec@((np.exp(-1j*time*eigen))*vec[0])
        dominant=np.argsort(abs(eigen))[:2]
        readings.append(dict(g_over_Jzz=g, predicted_first_peak_time_in_hbar_over_Jzz=time,
                             full_probability_at_predicted_time=abs(transferred[-1])**2,
                             isolated_doublet_gap_over_Jzz=abs(eigen[dominant[0]]-eigen[dominant[1]])))
    return dict(endpoint_nonzero_Q={str(i):n for i,n in enumerate(charge(ends)) if n},
                energy_offsets_in_six_time_orders=denoms, cubic_coefficient=perturbative,
                eight_state_offsets=offsets, cubic_held_out=readings)


def reachable(gates, mask):
    pairs=[tuple(p) for arm in gates for p in arm]
    assert len(pairs)==len(set(pairs))==13
    assert all(len(set(EDGES[i])&set(EDGES[j]))==1 for i,j in pairs)
    seen={START:0}
    states=[START]
    for s in states:
        for i,j in pairs:
            if (s>>i^s>>j)&1:
                v=s^(1<<i)^(1<<j)
                if v not in seen:
                    seen[v]=len(states)
                    states.append(v)
    bonds=[]
    for i,j in pairs:
        assert not (mask & ((1<<i)|(1<<j)))
        active=[(k,seen[s^(1<<i)^(1<<j)]) for k,s in enumerate(states) if (s>>i^s>>j)&1]
        bonds.append(np.asarray(active).T)
    qs=np.asarray([charge(s) for s in states],int)
    assert all(charge(s^mask)==list(q) and s^mask not in seen for s,q in zip(states,qs))
    diag=INP["Jzz"]*(np.sum(qs**2,axis=1)/2-bare_energy(START))
    return states,seen,bonds,qs,diag


def evolve(psi,bonds,diag,t):
    # Interaction-independent norm bound incl. common-energy shift; unit hbar.
    radius=np.max(abs(diag))+len(bonds)*abs(INP["g"])
    splits=max(1,math.ceil(radius*t/2))
    dt=t/splits
    for _ in range(splits):
        term=psi.copy()
        total=psi.copy()
        for k in range(1,25):
            acted=diag[:,None]*term
            for rows,cols in bonds:
                acted[rows]+=INP["g"]*term[cols]
            term=(-1j*dt/k)*acted
            total+=term
        psi=total
    err=splits*math.exp(2)*2**25/math.factorial(25)
    return psi,err


def run():
    gates=INP["hops_of_arrow_units"]
    routed=real_y(4)
    assert routed[0]==13 and list(routed[1])==INP["Y_arm_center_output_arm"]
    assert [[list(p) for p in arm] for arm in routed[2]]==gates
    assert [matching_count(s) for s in gates]==[1,1,1]
    mask=arrow_mask(INP["unknown_old_spectator"])
    states,idx,bonds,qs,diag=reachable(gates,mask)
    routes=[]
    for order in [(0,1,2),(2,1,0)]:
        s=START
        hist=[]
        for i in order:
            v=swap(s,gates[i])
            assert v is not None and (s^v).bit_count()==2*len(gates[i])
            hist.append(idx[v])
            s=v
        routes.append(hist)
    assert routes[0][-1]==routes[1][-1]
    last=routes[0][-1]
    records=[]
    for t in INP["times_per_interval_hbar_over_g"]:
        # Column pairs: left/right with full-arrow filters or with complete Q-only filters.
        # Column five evolves undisturbed throughout.
        psi=np.zeros((len(states),5),complex)
        psi[0,:]=1
        for j in range(3):
            psi,err=evolve(psi,bonds,diag,t)
            if j<2:
                for k in range(2):
                    pos=routes[k][j]
                    psi[np.arange(len(states))!=pos,k]=0
                    psi[~np.all(qs==qs[pos],axis=1),2+k]=0
        assert abs(np.linalg.norm(psi[:,4])-1)<1e-10
        rows=[]
        for k in (0,2):
            u,v=psi[last,k:k+2]
            bright=abs((u+v)/2)**2
            dark=abs((u-v)/2)**2
            rows.append(dict(branch_success=[abs(u)**2,abs(v)**2],relative_phase=np.angle(v/u),
                             bright_joint=bright,dark_joint=dark,
                             conditional_bright=bright/(bright+dark)))
        records.append(dict(interval=t,full_filters=rows[0],Q_filters=rows[1],
                            no_filter_exact_arrow_probability=abs(psi[last,4])**2,
                            no_filter_final_Q_probability=np.linalg.norm(psi[np.all(qs==qs[last],axis=1),4])**2,
                            analytic_taylor_amplitude_bound_3_intervals=3.01*err))
    return dict(round=3210,sites=64, fixed_network_dimension=len(states),
                short_step=shortest_details(INP["short_core_transfer_3_to_24"]),
                sorted_negative_A_snapshots=[[[i for i in range(NA) if qs[p,i]==-2]
                                              for p in route] for route in routes],
                Q_filter_class_sizes=[[int(np.sum(np.all(qs==qs[p],axis=1))) for p in route] for route in routes],
                endpoint_changed_edge_ids=[i for i in range(128) if (START^states[last])>>i&1],
                actual_fixed_local_gates=len(bonds), all_full_graph_matching_counts=[matching_count(s) for s in gates],
                original_spectator_hexagon=INP["unknown_old_spectator"], finite_windows=records)


def tidy(val):
    if isinstance(val,dict):return {k:tidy(v) for k,v in val.items()}
    if isinstance(val,list):return [tidy(v) for v in val]
    if isinstance(val,float):return float(format(val,".8g"))
    return val


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    path=HERE/"results.json"
    out=tidy(run())
    if arg.parse_args().check:
        assert out==json.loads(path.read_text(encoding="utf-8"))
        print("3210 actual charge exchange, fixed Hamiltonian, spectator and port checks passed")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
