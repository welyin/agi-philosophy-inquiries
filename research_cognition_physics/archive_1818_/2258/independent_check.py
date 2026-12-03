"""Independently enumerate finite reaction components and check a spectrally local loan."""
import argparse
from collections import defaultdict, deque
from fractions import Fraction as F
from itertools import product
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
INPUT=json.loads((HERE/"inputs.json").read_bytes())
LEVELS=[tuple(v) for v in INPUT["child_levels_energy_charge"]]
TOP=INPUT["bank_highest_rung"]
GAP=INPUT["parent_gap"]
LO=LEVELS.index((2,1))
HI=LEVELS.index((5,1))
NEG=LEVELS.index((2,-1))


def energy(s):
    return s[0]*GAP+LEVELS[s[1]][0]+LEVELS[s[2]][0]+s[3]+sum(s[4:])


def charge(s):
    return LEVELS[s[1]][1]+LEVELS[s[2]][1]


def occupation(s):
    return 2*s[0]+int(s[1]!=0)+int(s[2]!=0)


def replace(s, changes):
    v=list(s)
    for ix,val in changes.items():
        v[ix]=val
    return tuple(v)


def flip(s, kind, selector=None):
    p,a,b,w=s[:4]
    if kind=="coin":
        ix=selector
        if s[ix] and w<TOP:
            return replace(s,{3:w+1,ix:0})
        if not s[ix] and w>0:
            return replace(s,{3:w-1,ix:1})
    if kind=="stand" and bool(a)!=bool(b):
        return replace(s,{1:b,2:a})
    if kind=="energy":
        ix,z=selector
        e,q=LEVELS[s[ix]]
        if q==z and (e,w) in [(2,3),(5,0)]:
            return replace(s,{ix:LEVELS.index((7-e,z)),3:3-w})
    if kind=="birth":
        dest_a,dest_b=selector
        if (p,a,b)==(1,0,0):
            return replace(s,{0:0,1:dest_a,2:dest_b})
        if (p,a,b)==(0,dest_a,dest_b):
            return replace(s,{0:1,1:0,2:0})
    if kind=="bank" and (p,w) in [(1,0),(0,GAP)]:
        return replace(s,{0:1-p,3:GAP-w})
    return s


def finite_graph():
    ops=[("coin",4),("stand",None),("bank",None)]
    ops += [("energy",(ix,z)) for ix,z in product((1,2),(-1,1))]
    ops += [("birth",(i,j)) for i,(e,z) in enumerate(LEVELS) for j,(eb,zb) in enumerate(LEVELS)
            if e+eb==GAP and z+zb==0]
    states=list(product(range(2),range(5),range(5),range(TOP+1),range(2)))
    component={}
    groups=defaultdict(list)
    for s in states:
        if s in component:
            continue
        queue=deque([s])
        component[s]=s
        while queue:
            current=queue.popleft()
            groups[s].append(current)
            for kind,parameter in ops:
                target=flip(current,kind,parameter)
                assert flip(target,kind,parameter)==current
                assert (energy(current),charge(current))==(energy(target),charge(target))
                if energy(current)<GAP:
                    assert occupation(current)==occupation(target)
                if target not in component:
                    component[target]=s
                    queue.append(target)
    return component,groups


def coherent_loan(e):
    n=GAP-e
    # The original D remains 0. Each added unit coin has its own physical port.
    old=(0,LO,NEG,e-4,0)+(1,)*n
    new=(0,0,0,e,0)+(1,)*n
    loan=[("coin",i,1) for i in range(5,5+n)]
    prepare=[("energy",(1,1),1),("birth",(HI,NEG),1)]
    before=loan+prepare
    after=[(k,param,-sign) for k,param,sign in reversed(before)]
    ops=before+[("bank",None,1)]+after
    result=[]
    for initial,expected in ((old,new),(new,old)):
        state,phase=initial,1+0j
        trace=[]
        for name,param,sign in ops:
            target=flip(state,name,param)
            if state!=target:
                phase*=(-1j if sign==1 else 1j)
            assert energy(target)==GAP and charge(target)==0
            trace.append([target[0],target[1],target[2],target[3],sum(target[5:])])
            state=target
        assert state==expected and phase==1j
        result.append(trace)
    return {"additional_full_coins":n,"pulses":len(ops),"phase_both_columns":"+i",
            "trace_from_two_low":result[0],"trace_from_bank":result[1]}


def run():
    comp,groups=finite_graph()
    shell_ids=defaultdict(set)
    for s,key in comp.items():
        shell_ids[energy(s),charge(s)].add(key)
    out={}
    for e in (4,5,6):
        old=(0,LO,NEG,e-4,0)
        new=(0,0,0,e,0)
        assert comp[old]!=comp[new]
        case=coherent_loan(e)
        k=GAP-e
        availability=sum(F(math.comb(3,j)*2**(3-j),27) for j in range(k,4))
        out[str(e)]={**case,"closed_components_sizes":[len(groups[i]) for i in shell_ids[e,0]],
                     "old_component_size":len(groups[comp[old]]),
                     "new_component_size":len(groups[comp[new]]),
                     "availability_from_three_iid_one_third":str(availability)}
        out[str(e)]["closed_components_sizes"].sort()
    return {"states":len(comp),"energy_charge_shells":len(shell_ids),"reachable_components":len(groups),
            "fragmented_energy_charge_shells":sum(len(v)>1 for v in shell_ids.values()),"cases":out,
            "logical_Choi_scores":{"coherent_contact":1,"unread_which_intermediate_parent":0.5}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    blob=(json.dumps(run(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        if path.read_bytes()!=blob:
            raise SystemExit("independent 2258 mismatch")
    else:
        path.write_bytes(blob)
    print("2258 independent",hashlib.sha256(blob).hexdigest()[:12])

