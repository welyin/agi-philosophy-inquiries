"""Independent address-cost and achiral pair test for a four-child ring."""
import argparse
import hashlib
import json
import math
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, permutations, product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROUTES = list(permutations(range(4)))
EDGES = [(0,1),(1,2),(2,3),(3,0)]
DIAGONALS = [(0,2),(1,3)]


def read_qs():
    original=json.loads((HERE.parent/"2096"/"results.json").read_bytes())
    out={}
    for name,data in original.items():
        if not isinstance(data,dict) or "one_gap_absorption_release" not in data:
            continue
        p=F(data["one_gap_absorption_release"][0])
        u=F(data["two_gap_absorption_release"][0])
        qs=(1-4*p+6*u,4*p-12*u,6*u)
        assert list(map(str,qs))==data["kinetic_high_count_0_1_2_from_two_meters"]
        out[name]=qs
    assert len(out)==2
    return out


def is_diagonal(y):
    return sum(y)==2 and (y[0]==y[2] and y[1]==y[3])


def named_edge(qs):
    laws=[]
    for occupied_pairs in ([(0,1),(2,3)],[(1,2),(3,0)]):
        receipt=Counter({(0,0,0,0):qs[0]})
        for j in range(4):
            receipt[tuple(int(i==j) for i in range(4))]+=qs[1]/4
        for pair in occupied_pairs:
            receipt[tuple(int(i in pair) for i in range(4))]+=qs[2]/2
        def different(i,j):
            return sum(prob for word,prob in receipt.items() if word[i]!=word[j])
        site=[sum(prob*word[j] for word,prob in receipt.items()) for j in range(4)]
        assert set(site)=={(qs[1]+2*qs[2])/4}
        laws.append((sum(different(i,j) for i,j in EDGES)/4,
                     sum(different(i,j) for i,j in DIAGONALS)/2,different(0,1)))
    assert laws[0][:2]==laws[1][:2] and laws[1][2]-laws[0][2]==qs[2]
    return dict(common_ring_average=str(laws[0][0]),common_diagonal_average=str(laws[0][1]),
                first_edge_rates=[str(law[2]) for law in laws])


def mix(qs,f):
    receipt=Counter()
    stop_flow=Counter()
    # X is the original high/low word; pi physically routes entire packets.
    joint=Counter()
    for x in product(range(2),repeat=4):
        k=sum(x)
        if k>2:
            continue
        px=qs[k]/math.comb(4,k)
        for perm in ROUTES:
            y=tuple(x[j] for j in perm)
            if k==2:
                prob=f/8 if is_diagonal(y) else (1-f)/16
            else:
                prob=F(1,24)
            if not prob:
                continue
            mass=px*prob
            joint[x,perm]+=mass
            receipt[y]+=mass
            stop_flow[k]+=mass
    assert sum(receipt.values())==1 and [stop_flow[k] for k in range(3)]==list(qs)
    pi=Counter()
    xdist=Counter()
    for (x,route),m in joint.items():
        pi[route]+=m
        xdist[x]+=m
    assert set(pi.values())=={F(1,24)}
    mi=sum(float(m)*math.log2(float(m/(xdist[x]*pi[route]))) for (x,route),m in joint.items())
    divergence=sum(float(a)*math.log2(float(a/b)) for a,b in ((f,F(1,3)),(1-f,F(2,3))) if a)
    assert abs(mi-float(qs[2])*divergence)<3e-13
    def mismatch(links):
        rates=[sum(m*(y[i]!=y[j]) for y,m in receipt.items()) for i,j in links]
        assert len(set(rates))==1
        return rates[0]
    edge,diag=mismatch(EDGES),mismatch(DIAGONALS)
    pairs=F(2,3)*edge+F(1,3)*diag
    assert edge==(qs[1]+qs[2]*(1+f))/2 and diag==qs[1]/2+qs[2]*(1-f)
    assert pairs==qs[1]/2+2*qs[2]/3
    # A parity-even comparison flag does not learn the common parent sign at fixed x,route.
    for x in receipt:
        for i,j in EDGES+DIAGONALS:
            assert len({(s^x[i])^(s^x[j]) for s in (0,1)})==1
    return dict(edge=str(edge),diagonal=str(diag),uniform_pair=str(pairs),
                minimum_source_route_information_bits=round(max(0.,mi),10))


def run():
    cases={}
    unresolved_pair={}
    for name,qs in read_qs().items():
        cases[name]={str(f):mix(qs,f) for f in (F(0),F(1,3),F(1,2),F(1))}
        unresolved_pair[name]=named_edge(qs)
    # Average over all random circular rotations reproduces the extremal edge
    # laws even when original pair counts are not individually measured.
    for k in range(3):
        rates=[]
        for high in combinations(range(4),k):
            rates.append(F(sum((i in high)!=(j in high) for i,j in EDGES),4))
        assert (min(rates),max(rates))==[(F(0),F(0)),(F(1,2),F(1,2)),(F(1,2),F(1))][k]
    station=F(1,21)
    delta=F(89,250)**7
    margin=station-delta
    assert margin>0
    n=math.ceil(math.log(40)/(2*float(margin)**2))
    return dict(geometries=cases,named_edge_despite_equal_spatial_means=unresolved_pair,
                ideal_21_adjacent_vs_blind_margin=str(station),
                finite112_margin_21=round(float(margin),10),
                sufficient_fresh_ready_trials_per_route_95_joint=n)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    data=(json.dumps(run(),indent=2)+"\n").encode()
    if parser.parse_args().check:
        if data!=path.read_bytes():
            raise SystemExit("square chirality or address-information bound changed")
    else:
        path.write_bytes(data)
    print("2104 independent routing test",hashlib.sha256(data).hexdigest()[:12])

