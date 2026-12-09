"""Real hopping on original tetrahedra; rotated matter and finite-time independent readouts."""
import argparse
from collections import Counter
from itertools import combinations, permutations
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
DATA=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
OLD=runpy.run_path(str(HERE.parent/"3210"/"check.py"))
EDGES=OLD["EDGES"]
START=OLD["START"]
GATES=OLD["INP"]["hops_of_arrow_units"]
RING=OLD["arrow_mask"](DATA["reference_spectator"])
BONDS=[ij for g in GATES for ij in g]
SLOTS={b:{i%4:i for i,(_,c) in enumerate(EDGES) if c==b} for b in range(32,64)}
EVEN=[p for p in permutations(range(4)) if sum(x>y for x,y in combinations(p,2))%2==0]


def local_loop(d):
    x,y,z=(a for a in range(4) if a!=d)
    order=[(d,y),(x,d),(d,z)]
    start=(1<<d)|(1<<x)
    used=[]
    for moves in [order,list(reversed(order))]:
        s=start
        for i,j in moves:
            assert (s>>i&1) and not(s>>j&1)
            t=s^(1<<i)^(1<<j)
            used.append(tuple(sorted((s,t))))
            s=t
        assert s==(1<<y)|(1<<z)
    assert len(set(used))==6
    return used


def survey():
    loops=[local_loop(d) for d in range(4)]
    all_edges=sorted(set(sum(loops,[])))
    assert len(all_edges)==12 and all(sum(e in loop for loop in loops)==2 for e in all_edges)
    masks=[sum(1<<all_edges.index(e) for e in loop) for loop in loops]
    hist=Counter()
    neg=Counter()
    for num in range(1<<12):
        h=tuple((-1)**((num&m).bit_count()%2) for m in masks)
        hist[h]+=1
        neg[sum(a*b<0 for a,b in combinations(h,2))]+=1
        assert math.prod(h)==1
    return {"signatures":len(hist),"assignments_per_signature":sorted(set(hist.values())),
            "number_of_negative_core_port_pairs":{str(k):v for k,v in sorted(neg.items())}}


def sign(s,i,j,rule,p):
    b=EDGES[i][1]
    assert b==EDGES[j][1]
    a,c=sorted((p[i%4],p[j%4]))
    if rule=="uniform_jordan_wigner":
        mask=sum(1<<e for k,e in SLOTS[b].items() if a<p[k]<c)
    elif rule=="one_conditioned_bond":
        mask=1<<SLOTS[b][p.index(2)] if [a,c]==[0,1] else 0
    else:
        raise KeyError(rule)
    return (-1)**((s&mask).bit_count()%2)


def history(p,rule):
    records=[]
    sector={}
    for order in [(0,1,2),(2,1,0)]:
        s=START
        local=Counter()
        for k in order:
            for i,j in GATES[k]:
                assert (s>>i)&1 and not (s>>j)&1
                if sign(s,i,j,rule,p)<0:local[EDGES[i][1]]+=1
                s^=(1<<i)|(1<<j)
        records.append(local)
        sector[s]=True
    assert len(sector)==1
    return [b for b in SLOTS if (records[0][b]-records[1][b])%2]


def isolated_spectrum(b,d):
    slots=SLOTS[b]
    mask=sum(1<<i for i in slots.values())
    states=[(START&~mask)|(1<<slots[x])|(1<<slots[y]) for x,y in combinations(range(4),2)]
    diag=[OLD["bare_energy"](s)-OLD["bare_energy"](START) for s in states]
    output={}
    unsigned=None
    for rule in ["constant"]+DATA["rules"]:
        h=np.diag(diag)
        for i,s in enumerate(states):
            for other in set(range(4))-{d}:
                u,v=slots[d],slots[other]
                if (s>>u^s>>v)&1:
                    j=states.index(s^(1<<u)^(1<<v))
                    h[i,j]=1 if rule=="constant" else sign(s,u,v,rule,range(4))
        assert np.array_equal(h,h.T)
        moment=int(np.trace(np.linalg.matrix_power(h,6)))
        if unsigned is None: unsigned=moment
        hloop=1+(moment-unsigned)//12
        assert hloop in (-1,1) and moment-unsigned==12*(hloop-1)
        spectrum=[float(x) if abs(x)>1e-12 else 0. for x in np.linalg.eigvalsh(h)]
        output[rule]=dict(spectrum=spectrum, sixth_trace=moment,
                          loop_sign_from_spectrum=hloop)
    return dict(B=b,central_slot=d,held_arrow_diagonals=diag, spectra=output)


def evolution(columns,blocks,diag,t):
    radius=max(abs(diag))+len(BONDS)
    parts=math.ceil(t*radius/2)
    for _ in range(parts):
        term=columns.copy()
        total=columns.copy()
        for k in range(1,25):
            updated=diag[:,None]*term
            for row,col,factor in blocks:
                updated[row]+=factor[:,None]*term[col]
            term=updated*(-1j*t/(parts*k))
            total+=term
        columns=total
    return columns


def run():
    states,index,links,qs,diag=OLD["reachable"](GATES,RING)
    routes=[]
    for order in [(0,1,2),(2,1,0)]:
        path=[]
        s=START
        for k in order:
            s=OLD["swap"](s,GATES[k])
            path.append(index[s])
        routes.append(path)
    turns=[]
    readouts=[]
    for p in EVEN:
        # Check each physical port relabelling is effected by an actual proper cubic rotation.
        old_vec=np.array(OLD["RAW"]["bond_vectors"])
        rot=np.linalg.lstsq(old_vec,old_vec[list(p)],rcond=None)[0]
        assert np.max(abs(old_vec@rot-old_vec[list(p)]))<1e-10
        assert np.max(abs(rot-np.round(rot)))<1e-10 and abs(np.linalg.det(rot)-1)<1e-10
        for rule in DATA["rules"]:
            neg=history(p,rule)
            observed=(-1)**len(neg)
            active_ports=[p[85%4],p[87%4]]
            h=[-1]*4 if rule=="uniform_jordan_wigner" else [-1,-1,1,1]
            assert observed==h[active_ports[0]]*h[active_ports[1]]
            turns.append(dict(rotation=list(p),rule=rule,ports=sorted(active_ports),
                              negative_local_stars=neg,leading_relative_sign=observed))
            if list(p) not in [list(range(4)),DATA["held_out_rotation"]]: continue
            blocks=[]
            zmask=0
            for (i,j),(row,col) in zip(BONDS,links):
                signs=np.array([sign(states[x],i,j,rule,p) for x in row])
                changed=np.array([sign(states[x]^RING,i,j,rule,p) for x in row])*signs
                assert np.all(changed==changed[0])
                if changed[0]<0:
                    # The old marker can only meet single isolated swaps at a B-star.
                    assert sum(i in gate for gate in BONDS)==1
                    zmask^=1<<i
                blocks.append((row,col,signs))
            for (i,j),block in zip(BONDS,blocks):
                row,_,signs=block
                sense=(-1)**((zmask&((1<<i)|(1<<j))).bit_count()%2)
                assert all(sign(states[x]^RING,i,j,rule,p)==sense*f for x,f in zip(row,signs))
            cols=np.zeros((len(states),3),complex)
            cols[0]=1
            for k in range(3):
                cols=evolution(cols,blocks,diag,DATA["duration_g_over_hbar"])
                if k<2:
                    for b in range(2):
                        cols[~np.all(qs==qs[routes[b][k]],axis=1),b]=0
            last=routes[0][-1]
            u,v=cols[last,:2]
            bright,dark=abs((u+v)/2)**2,abs((u-v)/2)**2
            parity=((START^states[last])&zmask).bit_count()%2
            readouts.append(dict(rotation=list(p),rule=rule,relative_phase=float(np.angle(v/u)),
                                 bright=bright,dark=dark,conditional_bright=bright/(bright+dark),
                                 conditional_dark=dark/(bright+dark),
                                 unconditional_final=abs(cols[last,2])**2,
                                 record_phase=(-1)**parity, necessary_Z_frame_edge_mask=str(zmask)))
    return dict(round=3211, real_sign_survey=survey(), leading_rotations=turns,
                independent_single_star_spectra=[isolated_spectrum(43,3),isolated_spectrum(61,1)],
                finite_readouts=readouts)


def tidy(v):
    if isinstance(v,dict):return {k:tidy(x) for k,x in v.items()}
    if isinstance(v,list):return [tidy(x) for x in v]
    if isinstance(v,float):return float(format(v,".8g"))
    return v


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"results.json"
    out=tidy(run())
    if parser.parse_args().check:
        assert out==json.loads(path.read_text(encoding="utf-8"))
        print("3211 local signs, twelve physical rotations and finite propagation passed")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
