"""Transfer a coherent charged packet, including its actual charge and six arrows."""

import argparse
from collections import Counter, deque
from decimal import Decimal, localcontext
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
IN=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
OLD=runpy.run_path(str(HERE.parent/"3199"/"check.py"))
_,COORD,EDGE,_=OLD["graph"]([2,2,2])
CHARGE=lambda b: OLD["charges"](b,EDGE,len(COORD))
ENERGY=lambda b: OLD["energy"](CHARGE(b))
SR,DR=IN["source_ring"],IN["destination_ring"]
PROTECTED={i for i,e in enumerate(EDGE) if set(e)&set(IN["frozen_spectators"])}
ORIGIN={v for i in SR for v in EDGE[i]}
FOOT={i for i,e in enumerate(EDGE) if set(e)&ORIGIN}


def flip(bits, ids):
    copy=bits.copy()
    for i in ids:
        copy[i]^=1
    return copy


def target(start, ice, triple):
    """Fix all boundary data, then route surplus unit charge via residual arrows."""
    goal=CHARGE(start)
    for v in IN["moved_source_nodes"]:
        goal[v]=0
    for v in triple:
        goal[v]=1
    # Restore each source-star edge to the earlier ice if compatible with the
    # spectator pins. An explicitly declared relaxed subset can be found below.
    def attempt(anchors):
        fixed=PROTECTED | set(DR) | set(anchors)
        bits=start.copy()
        for i in anchors:
            bits[i]=ice[i]
        for _ in range(40):
            q=CHARGE(bits)
            excess=[i for i in range(64) if q[i]>goal[i]]
            if not excess:
                assert q==goal
                return bits
            # Each path lowers one surplus and fills one deficit, keeping all pins.
            prev={i:None for i in excess}
            frontier=deque(excess)
            sink=None
            while frontier and sink is None:
                v=frontier.popleft()
                for k,(a,b) in enumerate(EDGE):
                    if k in fixed:
                        continue
                    tail,head=(a,b) if bits[k] else (b,a)
                    if tail!=v or head in prev:
                        continue
                    prev[head]=(v,k)
                    if q[head]<goal[head]:
                        sink=head
                        break
                    frontier.append(head)
            if sink is None:
                return None
            while prev[sink] is not None:
                sink,i=prev[sink]
                bits[i]^=1
        raise AssertionError("Unbalanced target")
    allowed=sorted(FOOT-PROTECTED)
    answer=attempt(allowed)
    if answer is not None:
        return answer
    # The old source site 0 has two outgoing pristine ring arrows and a
    # now-saturated negative spectator: all six pristine values may conflict.
    from itertools import combinations
    for n in [1,2,3]:
        cases=sorted(combinations(allowed,n),key=lambda d:(len(set(d)&set(SR)),d))
        for dropped in cases:
            answer=attempt(set(allowed)-set(dropped))
            if answer is not None:
                return answer
    return attempt(set())


def shortest(start,goal):
    queue=deque([[start]])
    seen={start}
    while queue:
        path=queue.popleft()
        if path[-1]==goal:
            return path
        for j,e in enumerate(EDGE):
            if j not in seen and j not in PROTECTED and set(EDGE[path[-1]]) & set(e):
                seen.add(j)
                queue.append(path+[j])
    raise ValueError("No bus route")


def route(source,goal):
    states=[b.copy() for b in source]
    slots=list(zip(*states))
    targets=list(zip(*goal))
    assert Counter(slots)==Counter(targets)
    pulses=[]
    while slots!=targets:
        bad=[i for i in range(len(slots)) if slots[i]!=targets[i]]
        choices=[]
        for i in bad:
            for j in bad:
                if slots[j]==targets[i]:
                    path=shortest(i,j)
                    choices.append((-int(slots[i]==targets[j]),len(path),path))
        _,_,path=min(choices)
        moves=list(zip(path,path[1:]))
        for i,j in moves+moves[-2::-1]:
            if slots[i]==slots[j]:
                # Swapping identical signatures is unnecessary for both codewords.
                continue
            pulses.append([i,j])
            slots[i],slots[j]=slots[j],slots[i]
    return pulses


def energy_jump(bits,i,j):
    if bits[i]==bits[j]:
        return None
    temp=bits.copy()
    temp[i],temp[j]=temp[j],temp[i]
    return ENERGY(temp)-ENERGY(bits)


def certify_pulses():
    """Bound the non-swapped amplitude of the three seven-duration prescriptions."""
    worst=Decimal(0)
    with localcontext() as ctx:
        ctx.prec=64
        for key,times in IN["alternating_positive_XY_and_idle_durations"].items():
            for gap in key.split(","):
                d=Decimal(gap)/2
                a,x,y,z=map(Decimal,[1,0,0,0])
                for idx,dt in enumerate(times):
                    t=Decimal(dt)
                    h=Decimal(int(idx%2==0))
                    omega2=h*h+d*d
                    arg2=omega2*t*t
                    assert arg2<16
                    ct=co=Decimal(1)
                    st=si=t
                    for n in range(1,40):
                        ct*=-arg2/((2*n-1)*(2*n))
                        st*=-arg2/((2*n)*(2*n+1))
                        co+=ct
                        si+=st
                    vx,vz=h*si,d*si
                    a,x,y,z=(co*a-vx*x-vz*z,co*x+a*vx-vz*y,
                             co*y+vz*x-vx*z,co*z+a*vz+vx*y)
                worst=max(worst,abs(a)+abs(z))
    assert worst < Decimal("1e-11")
    return float(worst)


def block_product(e,d,segments):
    block=np.eye(2,dtype=complex)
    for coupling,dt in segments:
        w,v=np.linalg.eigh(np.array([[e,coupling],[coupling,e+d]]))
        block=(v*np.exp(-1j*dt*w))@v.T@block
    return block


def exact_segments(gap):
    if gap==0:
        return [(1.,math.pi/2)]
    det=abs(gap)/2
    on=math.pi/(2*math.sqrt(2)*det)
    return [(det,on),(0.,math.pi/(2*det)),(det,on)]


def transport(source,goal,pulses):
    states=[b.copy() for b in source]
    phases=np.ones(2,dtype=complex)
    duration=0.
    maximum=max(ENERGY(b) for b in states)
    hard=[]
    counts=Counter()
    width=0.
    max_coupling=0.
    gates=[]
    for n,(i,j) in enumerate(pulses):
        delta=[energy_jump(b,i,j) for b in states]
        nonzero=sorted({abs(d) for d in delta if d is not None})
        if len(nonzero)==1 and nonzero[0]==0:
            segments=exact_segments(0)
            counts["resonant"]+=1
        elif len(nonzero)==1:
            segments=exact_segments(nonzero[0])
            counts["compensated"]+=1
        else:
            key=",".join(str(int(v)) for v in nonzero)
            if key not in IN["alternating_positive_XY_and_idle_durations"]:
                return None
            slots=IN["alternating_positive_XY_and_idle_durations"][key]
            segments=[(float(k%2==0),float(v)) for k,v in enumerate(slots)]
            hard.append([n,i,j,delta])
            counts["paired_detunings"]+=1
        elapsed=sum(dt for _,dt in segments)
        max_coupling=max(max_coupling,max(amp for amp,_ in segments))
        gates.append([i,j,nonzero])
        duration+=elapsed
        for label,(b,d) in enumerate(zip(states,delta)):
            e=ENERGY(b)
            if d is None:
                phases[label]*=np.exp(-1j*e*elapsed)
                continue
            block=block_product(e,d,segments)
            amp=block[1,0]
            phases[label]*=amp/abs(amp)
            if len(nonzero)==1:
                assert abs(abs(amp)-1)<2e-12
            b[i],b[j]=b[j],b[i]
            maximum=max(maximum,ENERGY(b))
        # Two logical basis states differ on six arrows, so one two-arrow
        # error and the intended outputs occupy disjoint blocks.
        if len(nonzero)>1:
            width+=math.sqrt(2)*1e-11
        assert sum(x!=y for x,y in zip(*states))==6
        assert all(all(b[l]==source[0][l] for l in PROTECTED) for b in states)
    assert states==goal
    # A physical phase restoration on a target edge controlled by a known neighbor.
    raw=float(np.angle(phases[1]/phases[0]))
    fixes=[]
    for i in DR:
        for j,pair in enumerate(EDGE):
            if j in DR or j in PROTECTED or not(set(EDGE[i]) & set(pair)):
                continue
            ds=[energy_jump(b,i,j) for b in states]
            if ds.count(None)!=1:
                continue
            label=0 if ds[0] is not None else 1
            d=ds[label]
            if not d:
                continue
            e=ENERGY(states[label])
            seg=exact_segments(d)
            unit=block_product(e,d,seg)
            once=sum(t for _,t in seg)
            relative=unit[1,0]*unit[0,1]*np.exp(1j*2*e*once)
            if label==0:
                relative=relative.conjugate()
            freq=d if label==1 else -d
            delay=(np.sign(freq)*np.angle(phases[1]/phases[0]*relative))%(2*math.pi)/abs(freq)
            assert abs(np.angle(phases[1]/phases[0]*relative*np.exp(-1j*freq*delay)))<1e-10
            fixes.append((2*once+delay,i,j,float(delay),label,d))
    correction=min(fixes)
    max_coupling=max(max_coupling, abs(correction[-1])/2)
    maximum=max(maximum,ENERGY(states[-1])+correction[-1])
    return {"counts":dict(counts),"hard_pulses":hard,"pulse_absolute_gaps":gates,
            "transport_duration_hbar_over_Jzz":duration,
            "phase_correction_duration_bonds_wait_active_label_gap":list(correction),
            "full_duration_hbar_over_Jzz":duration+correction[0],"peak_addressed_XY_over_Jzz":max_coupling,
            "relative_output_phase_rad":raw,
            "operator_norm_error_on_code_upper":width,"ideal_path_peak_Jzz":maximum,
            "unknown_partner_infidelity_upper":width**2}


def solve():
    ice=list(map(int,OLD["INPUT"]["initial_ice_bits_in_edge_order"]))
    s0=list(map(int,OLD["INPUT"]["expected_final_bits_in_edge_order"]))
    i,j=IN["initial_exchange"]
    s0[i],s0[j]=s0[j],s0[i]
    s1=flip(s0,SR)
    assert CHARGE(s0)==CHARGE(s1)
    options=[]
    for triple in IN["destination_triples"]:
        out=target(s0,ice,triple)
        if out is None:
            continue
        for base in [out,flip(out,DR)]:
            goals=[base,flip(base,DR)]
            assert CHARGE(goals[0])==CHARGE(goals[1])
            p=route([s0,s1],goals)
            grade=transport([s0,s1],goals,p)
            if grade is not None:
                options.append(((len(grade["hard_pulses"]),len(p)),triple,goals,p,grade))
    _,triple,goals,pulses,res=min(options,key=lambda item:item[0])
    baseline=goals[0]
    start_foot=sorted(i for i in FOOT if ice[i]!=baseline[i])
    src_bits=[baseline[k] for k in SR]
    assert all(src_bits==[b[k] for k in SR] for b in goals)
    assert all(CHARGE(b)[v]==0 for v in ORIGIN for b in goals)
    assert ice[0]==ice[3]==1 and 2 in PROTECTED and baseline[2]==1
    assert sum(baseline[k]!=ice[k] for k in SR)>=1
    assert set(triple).isdisjoint(ORIGIN)
    return {"decimal_verification_max_residual":certify_pulses(),
        "source_sites":IN["moved_source_nodes"],"destination_sites":triple,
        "empty_old_six_common_arrows":src_bits,"old_six_deviations_vs_virgin_ice":[k for k in SR if ice[k]!=baseline[k]],
        "old_support_star_residual_vs_virgin_ice":start_foot,
        "protected_old_star_deviations":[i for i in start_foot if i in PROTECTED],
        "fixed_spectator_incident_links":len(PROTECTED),"changed_outside_both_rings":
            [i for i in range(128) if i not in SR+DR and baseline[i]!=s0[i]],
        "reference_source_bits":"".join(map(str,s0)),"reference_final_bits":"".join(map(str,baseline)),
        "endpoint_nonzero_Q":{str(i):q for i,q in enumerate(CHARGE(baseline)) if q},
        "local_XY_swaps":pulses,"number_of_addressed_swaps":len(pulses),**res}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    if isinstance(x,float):
        return float(f"{x:.9g}")
    return x


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    ans=rounded(solve())
    path=HERE/"results.json"
    if ap.parse_args().check:
        assert ans==json.loads(path.read_text(encoding="utf-8"))
        print("3204 charged transport check passed")
    else:
        path.write_text(json.dumps(ans,indent=2)+"\n",encoding="utf-8")
