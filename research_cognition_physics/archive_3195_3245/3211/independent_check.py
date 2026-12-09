"""A uniform orientation-sensitive hopping law on the original tetrahedra."""
import argparse
from collections import Counter
from itertools import combinations, permutations, product
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent
OLD=runpy.run_path(str(HERE.parent/"3210"/"check.py"))
E=OLD["EDGES"]
SEED=OLD["START"]
ARMS=OLD["INP"]["hops_of_arrow_units"]
MASK=OLD["arrow_mask"](OLD["INP"]["unknown_old_spectator"])
STARS={b:sorted((k for k,e in enumerate(E) if e[1]==b),key=lambda k:k%4) for _,b in E}
PHI=math.pi/12


def parity(values):
    return (-1)**sum(a>b for a,b in combinations(values,2))


def local(s,i,j):
    assert (s>>i)&1 and not ((s>>j)&1)
    b=E[i][1]
    assert b==E[j][1]
    spectators=[h for h in STARS[b] if h not in (i,j)]
    bits=[(s>>h)&1 for h in spectators]
    if bits[0]==bits[1]:
        return 0
    c,d=sorted(spectators,key=lambda h:-(s>>h&1))
    return parity([e%4 for e in (i,j,c,d)])


def pathway(s,arms,order):
    phases=Counter()
    points=[s]
    for u in order:
        for i,j in arms[u]:
            if not (s>>i)&1 or (s>>j)&1:
                return None
            chi=local(s,i,j)
            s^=(1<<i)|(1<<j)
            assert local(s,j,i)==-chi
            phases[E[i][1]]+=chi
        points.append(s)
    return points,phases


def route_census():
    q=OLD["charge"](SEED)
    a,c=3,6
    pairs=OLD["SHARED"]
    na=OLD["NA"]
    certs=[]
    for o in range(na):
        if q[o] or (a,o) not in pairs or (c,o) not in pairs:
            continue
        empty=SEED&~sum(1<<k for k,(v,_) in enumerate(E) if v==o)
        for b in range(na):
            if q[b] or (o,b) not in pairs:
                continue
            ban={i for i in range(na) if q[i]}|{o,b}
            options=[OLD["routes"](SEED,o,a,ban,4),OLD["routes"](empty,b,o,ban,4),
                     OLD["routes"](SEED,o,c,ban,4)]
            for arms in product(*options):
                if any(len({E[i][1] for i,j in u})!=len(u) for u in arms):
                    continue
                l=pathway(SEED,arms,(0,1,2))
                r=pathway(SEED,arms,(2,1,0))
                if l and r and l[0][-1]==r[0][-1]:
                    certs.append(((o,b),sum(map(len,arms)),sum(l[1].values())-sum(r[1].values())))
    return {"traces":len(certs),"different_Y_center_output_pairs":sorted(map(list,set(c[0] for c in certs))),
            "lengths":dict(sorted(Counter(str(x[1]) for x in certs).items())),
            "signed_differences":dict(sorted(Counter(str(x[2]) for x in certs).items()))}


def finite_windows():
    states,idx,rows,_,diag=OLD["reachable"](ARMS,MASK)
    paths=[pathway(SEED,ARMS,order)[0] for order in ((0,1,2),(2,1,0))]
    routes=[[idx[x] for x in path] for path in paths]
    pulses=[p for arm in ARMS for p in arm]
    anchor,=[j for i,j in pulses if E[j][1]==42]
    terms=[]
    for (i,j),(dst,src) in zip(pulses,rows):
        chis=[]
        for k,h in zip(src,dst):
            s,v=states[k],states[h]
            u,w=(i,j) if s>>i&1 else (j,i)
            chi=local(s,u,w)
            dchi=local(s^MASK,u,w)-chi
            assert dchi==-2*((v>>anchor&1)-(s>>anchor&1))
            chis.append(chi)
        amp=np.exp(1j*PHI*np.array(chis))
        terms.append((dst,src,amp))
    def propagator(start,end,t,n):
        # Lanczos tridiagonal spectral integral; only a single matrix element is needed.
        v=np.zeros(len(states),complex)
        v[start]=1
        w=np.zeros_like(v)
        last=0
        alpha=[]
        beta=[]
        target=[]
        for h in range(n):
            target.append(v[end])
            nv=diag*v
            for dst,src,amp in terms:
                nv[dst]+=amp*v[src]
            a=np.vdot(v,nv)
            assert abs(a.imag)<1e-11
            alpha.append(a.real)
            nv-=a.real*v+last*w
            last=np.linalg.norm(nv)
            if h+1<n:
                beta.append(last)
            w,v=v,nv/last
        values,U=np.linalg.eigh(np.diag(alpha)+np.diag(beta,1)+np.diag(beta,-1))
        return ((np.exp(-1j*values*t)*U[0])@U.T)@target
    result=[]
    for t in (0.5,1.0):
        values=[]
        for n in (34,48):
            branches=[]
            for route in routes:
                branches.append(np.prod([propagator(a,b,t,n) for a,b in zip(route[:-1],route[1:])]))
            u,v=branches
            bright=abs((u+v)/2)**2
            dark=abs((u-v)/2)**2
            values.append([bright,dark,bright/(bright+dark),np.angle(v/u)])
        assert np.allclose(values[0],values[1],rtol=1e-6,atol=1e-18)
        bright,dark,frac,rel=values[-1]
        result.append({"g_time":t,"bright_joint":float(f"{bright:.7g}"),"dark_joint":float(f"{dark:.7g}"),
                       "conditional_bright":float(f"{frac:.7g}"),"right_minus_left_rad":round(rel,7)})
    return result


def compute():
    phases=[]
    for initial in (SEED,SEED^MASK):
        x,s=pathway(initial,ARMS,(0,1,2))
        y,t=pathway(initial,ARMS,(2,1,0))
        assert x[-1]==y[-1]
        dif={str(b):s[b]-t[b] for b in sorted(s|t) if s[b]!=t[b]}
        phases.append({"arm_totals":[sum(s.values()),sum(t.values())],"per_star_differences":dif})
    assert phases[0]["per_star_differences"]=={"43":-6,"61":-6}
    assert phases[1]["per_star_differences"]==phases[0]["per_star_differences"]
    assert all(len({E[i][1] for i,j in u})==len(u) for u in ARMS)
    tri=[(0,1,3,2),(1,2,3,0),(2,0,3,1)]
    star=STARS[35]
    probe=SEED
    face=0
    offsets=[]
    for i,j,c,d in tri:
        face+=local(probe,star[i],star[j])
        probe^=(1<<star[i])|(1<<star[j])
        offsets.append(OLD["bare_energy"](probe)-OLD["bare_energy"](SEED))
    assert probe==SEED and offsets==[1,1,0]
    assert face==-3
    assert all(parity([p[x] for x in t])==parity(p)*parity(t)
               for p in permutations(range(4)) for t in permutations(range(4)))
    census=route_census()
    assert set(census["signed_differences"])=={"-12"}
    return {"round":3211,"phi_rad":round(PHI,10),"phase_counts":phases,"independent_face_coefficient":face,
            "actual_calibration_star":35,"slot_edges":star,"face_intermediate_energies_in_Jzz":offsets,
            "face_quadratures_plus_sin_cos":[round((1+math.sin(face*PHI))/2,10),round((1+math.cos(face*PHI))/2,10)],
            "Y_leading_bright_upper_for_face_phase_error_0p03":round(math.sin(2*0.03)**2,10),
            "old_record_fidelity_without_phase_correction":round(math.cos(PHI)**2,10),
            "bounded_two_stream_search":census,"original_network_with_13_links":finite_windows()}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    values=compute()
    file=HERE/"independent_results.json"
    if ap.parse_args().check:
        assert json.loads(file.read_text(encoding="utf-8"))==values
    else:
        file.write_text(json.dumps(values,indent=2)+"\n",encoding="utf-8")
    print("3211 oriented tetrahedral audit passed")
