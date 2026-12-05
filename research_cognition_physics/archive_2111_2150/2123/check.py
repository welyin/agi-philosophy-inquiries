"""Exact rational Poisson certificate; two fixed-winding integer flows and local routes."""
import argparse
from collections import deque
from fractions import Fraction as F
import hashlib
from itertools import product
import json
import math
from math import lcm
from pathlib import Path

HERE=Path(__file__).resolve().parent


def geometry(L):
    sites=list(product(range(L),repeat=3))
    by_coord={x:i for i,x in enumerate(sites)}
    def shift(v,axis,k):
        q=list(sites[v])
        q[axis]=(q[axis]+k)%L
        return by_coord[tuple(q)]
    edge=[(u,shift(u,a,1),a) for u in range(len(sites)) for a in range(3)]
    return sites,by_coord,shift,edge


def rational_potential(side,r,sites):
    # 2cos(2*pi*n/6) and 4sin²(pi*n/6) are integers on this registered lattice.
    assert side==6
    cosine=(2,1,-1,-2,-1,1)
    lap=(0,1,3,4,3,1)
    spec=lcm(*range(1,13))
    den=2*side**3*spec
    modes=[(k,spec//sum(lap[t] for t in k)) for k in sites if any(k)]
    phi=[]
    for x in sites:
        val=0
        for k,weight in modes:
            phase=sum(a*b for a,b in zip(x,k))
            val+=weight*(cosine[phase%6]-cosine[(phase-r*k[0])%6])
        phi.append(val)
    return phi,den


def div(flow,edges,n):
    val=[0]*n
    for f,(a,b,_) in zip(flow,edges):
        val[a]+=f
        val[b]-=f
    return val


def sums(flow):
    return [sum(flow[a::3]) for a in range(3)]


def floor_round(num,den,edges,b):
    """Round inside the unit boxes by an integral, residual-capacity max flow."""
    n=len(b)
    flow=[v//den for v in num]
    div0=div(flow,edges,n)
    adj=[[] for _ in range(n+2)]
    def arc(u,v,capacity):
        iu=len(adj[u]);iv=len(adj[v])
        adj[u].append([v,iv,capacity])
        adj[v].append([u,iu,0])
        return iu
    loc={}
    for i,(u,v,_) in enumerate(edges):
        if num[i]%den:
            loc[i]=(u,arc(u,v,1))
    demand=0
    for i,z in enumerate(b):
        supply=z-div0[i]
        if supply>0:
            arc(n,i,supply)
            demand+=supply
        elif supply<0:
            arc(i,n+1,-supply)
    while demand:
        queue=deque([n]);pred={n:None}
        while queue and n+1 not in pred:
            u=queue.popleft()
            for j,(v,_,cap) in enumerate(adj[u]):
                if cap>0 and v not in pred:
                    pred[v]=(u,j)
                    queue.append(v)
        assert n+1 in pred
        v=n+1
        while v!=n:
            u,j=pred[v]
            reverse=adj[u][j][1]
            adj[u][j][2]-=1
            adj[v][reverse][2]+=1
            v=u
        demand-=1
    for i,(u,j) in loc.items():
        flow[i]+=1-adj[u][j][2]
    assert div(flow,edges,n)==b
    assert all(abs(v*den-z)<den for v,z in zip(flow,num))
    return flow


def correct_lines(flow,num,den,sites,wanted,L):
    for a in range(3):
        delta=sums(flow)[a]-wanted[a]
        assert delta%L==0 and abs(delta//L)<=L**2
        if not delta:
            continue
        sign=-1 if delta>0 else 1
        lines={}
        for v,x in enumerate(sites):
            key=tuple(x[i] for i in range(3) if i!=a)
            lines.setdefault(key,[]).append(3*v+a)
        def cost(line):
            return sum(den+2*sign*(flow[i]*den-num[i]) for i in line)
        ordered=sorted(lines.values(),key=cost)
        for line in ordered[:abs(delta)//L]:
            for i in line:
                flow[i]+=sign
    assert sums(flow)==wanted


def link_walk(flow,edges,sites,shift,L):
    # Decompose the target-minus-initial integer flow into oriented simple cycles.
    # Connect cycles to 0 by retraced paths; make one zero-winding word.
    rem=flow[:]
    total=sum(map(abs,rem));cycles=0;word=[]
    def outgoing(v):
        for a in range(3):
            u=shift(v,a,-1)
            if rem[3*v+a]>0:
                return (a,1,3*v+a,shift(v,a,1))
            if rem[3*u+a]<0:
                return (a,-1,3*u+a,u)
        raise AssertionError("nonzero flow ended before a cycle")
    while any(rem):
        edge=next(i for i,z in enumerate(rem) if z)
        start=edges[edge][0 if rem[edge]>0 else 1]
        pos=start;seen={};steps=[]
        while pos not in seen:
            seen[pos]=len(steps)
            item=outgoing(pos)
            steps.append(item)
            pos=item[-1]
        cycle=steps[seen[pos]:]
        conn=[]
        for a,j in enumerate(sites[pos]):
            travel=j if j<=L//2 else j-L
            conn.extend([(a,1 if travel>0 else -1)]*abs(travel))
        word.extend(conn)
        for a,sign,i,_ in cycle:
            rem[i]-=sign
            word.append((a,sign))
        word.extend((a,-sign) for a,sign in reversed(conn))
        cycles+=1
    # Every interchange of two different axes is precisely one oriented local face.
    # Axis-preserving sorting is followed only by free backtrack cancellations.
    axes=[0,0,0]
    swaps=0
    recovered=[0]*len(flow)
    v=0
    for a,sign in word:
        swaps+=sum(axes[a+1:]);axes[a]+=1
        u=shift(v,a,sign)
        recovered[3*(v if sign==1 else u)+a]+=sign
        v=u
    assert recovered==flow and v==0
    assert all(sum(s for b,s in word if b==a)==0 for a in range(3))
    return {"difference_l1":total,"cycle_count":cycles,"routed_word_length":len(word),
            "constructive_adjacent_face_swaps":swaps}


def unrestricted_witness(edges,sites,srcdiv,target,m):
    import heapq
    n=len(sites); adj=[[] for _ in sites]
    for i,(u,v,_) in enumerate(edges):
        adj[u].append((v,i,1));adj[v].append((u,i,-1))
    flux=[0]*len(edges);price=[0]*n
    for _ in range(m):
        dist=[math.inf]*n;dist[0]=0
        prev=[None]*n;queue=[(0,0)]
        while queue:
            value,u=heapq.heappop(queue)
            if dist[u]!=value:
                continue
            for v,i,sgn in adj[u]:
                cost=1+2*sgn*flux[i]+price[u]-price[v]
                assert cost>=0
                if value+cost<dist[v]:
                    dist[v]=value+cost;prev[v]=(u,i,sgn)
                    heapq.heappush(queue,(dist[v],v))
        price=[p+d for p,d in zip(price,dist)]
        v=target
        while v!=0:
            v,i,sgn=prev[v]
            flux[i]+=sgn
    assert div(flux,edges,n)==srcdiv
    for i,(u,v,_) in enumerate(edges):
        assert abs(2*flux[i]+price[u]-price[v])<=1
    return flux


def solve():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    old=json.loads((HERE/cfg["fixed_input"]).read_text(encoding="utf-8"))
    receipt=json.loads((HERE/cfg["static_receipt"]).read_text(encoding="utf-8"))
    src=json.loads((HERE/cfg["source"]).read_text(encoding="utf-8"))
    L,r,m=cfg["side"],cfg["separation"],cfg["pairs"]
    assert old["exact_side"]==L and m in old["paired_descendants_per_pole"]
    sites,idx,shift,edges=geometry(L)
    t=idx[(r,0,0)]
    phi,den=rational_potential(L,r,sites)
    srcdiv=[0]*len(sites);srcdiv[0]=m;srcdiv[t]=-m
    gradient=[m*(phi[u]-phi[v]) for u,v,_ in edges]
    assert div(gradient,edges,len(sites))==[den*z for z in srcdiv]
    assert sums(gradient)==[0,0,0]
    urel=F(phi[0]-phi[t],2*den)
    old_case=next(c for c in receipt["exact_cases"] if c["sink"]==[r,0,0])
    old_min=next(x["work"] for x in old_case["exact"] if x["pairs"]==m)
    unrestricted=unrestricted_witness(edges,sites,srcdiv,t,m)
    assert sum(x*x for x in unrestricted)==2*old_min
    target_sums=sums(unrestricted)
    harmonic_budget=2*len(sites)*(F(old_min)-m*m*urel)
    max_x_sum=L*(math.isqrt(harmonic_budget.numerator//harmonic_budget.denominator)//L)
    assert abs(float(urel)-old_case["relaxed"])<1e-10
    uniform=F(3*len(edges),16*m*m)
    output={}
    for label,step in (("short",r),("reverse_long",r-L)):
        initial=[0]*len(edges)
        pos=0
        for _ in range(abs(step)):
            prev=pos;pos=shift(pos,0,1 if step>0 else -1)
            initial[3*(prev if step>0 else pos)]+=m*(1 if step>0 else -1)
        assert pos==t and div(initial,edges,len(sites))==srcdiv
        wanted=sums(initial)
        assert wanted[0]*den%len(sites)==0
        num=[x+(wanted[a]*den//len(sites)) for x,(_,_,a) in zip(gradient,edges)]
        flow=floor_round(num,den,edges,srcdiv)
        correct_lines(flow,num,den,sites,wanted,L)
        assert div(flow,edges,len(sites))==srcdiv
        lower=urel+F(step*step,2*L**3)
        realized=F(sum(v*v for v in flow),2*m*m)
        assert lower<=realized
        assert all(abs(z*den-x)<2*den for z,x in zip(flow,num))
        route=link_walk([x-y for x,y in zip(flow,initial)],edges,sites,shift,L)
        # Every intermediate sorted/unsorted word has at most the original
        # word length, independently of how many adjacent swaps have elapsed.
        bound=m+route["routed_word_length"]+4
        route["safe_peak_abs_n_one_borrowed_carrier"]=bound
        route["safe_each_bank_half_rung_capacity"]=bound**2
        route["safe_max_local_hops_per_update"]=6*(L//2)+4
        output[label]={"sum_x_initial":wanted[0],"seam_x_last_to_zero":sum(flow[3*i] for i,x in enumerate(sites) if x[0]==L-1),
            "real_min_over_m2":float(lower),"universal_integer_upper":float(lower+uniform),
            "exactly_attained_upper":float(realized),"worked_configuration_energy":float(realized*m*m),
            "peak_abs_n_in_worked_endpoint":max(map(abs,flow)),
            "minimum_signed_loops_to_mean_zero":abs(wanted[0])//L,
            "minimum_primitive_x_turns_to_any_global_minimizer_at_least":
                max(0,abs(wanted[0])-max_x_sum)//L,
            "signed_primitive_turns_to_specific_global_minimizer":[(v-u)//L for u,v in zip(wanted,target_sums)],
            "explicit_face_routing":route}
    assert output["short"]["universal_integer_upper"]<output["reverse_long"]["real_min_over_m2"]
    assert old_min/m**2<output["short"]["real_min_over_m2"]
    mn=src["additional_matter_dictionary"]["N"]["pinned_energy"]
    mc=src["additional_matter_dictionary"]["C"]["pinned_energy"]
    return {"period":L,"pairs":m,"real_unconstrained_exact_fraction":str(urel),
            "one_dual_certified_global_minimizer_axis_sums":target_sums,
            "any_global_minimizer_abs_x_sum_upper":max_x_sum,
            "unrestricted_exact_integer_work":old_min,"unrestricted_exact_per_squared_count":old_min/m**2,
            "fixed_winding_rounding_per_squared_count":float(uniform),"sectors":output,
            "actual_tree":{"births":2*m-1,"available_blank_slots":2*m-1,"neutral_to_pair_events":m,
             "charged_to_charged_neutral_events":m-1,"pinned_creation_work":2*m*mc-mn},
            "minimum_abs_flux_on_one_incident_edge":(m+5)//6}


def normalize(x):
    if isinstance(x,dict):
        return {k:normalize(v) for k,v in x.items()}
    return round(x,10) if isinstance(x,float) else x


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    val=normalize(solve())
    dest=HERE/"results.json"
    raw=(json.dumps(val,ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode()
    if opts.check:
        assert json.loads(dest.read_text(encoding="utf-8"))==val
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
