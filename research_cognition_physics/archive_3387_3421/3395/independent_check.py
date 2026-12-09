"""Exact integer hopping coefficients on the three-square graph; no angular quadrature."""
import argparse
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
FULL = (1 << 12) - 1
ZERO = (0,) * 7


def plus(a, b):
    return tuple(x+y for x,y in zip(a,b))


def minus(a, b):
    return tuple(x-y for x,y in zip(a,b))


def basis(index):
    return tuple(int(j == index) for j in range(7))


def graph(columns):
    adj = [[] for _ in range(12)]
    edges = []
    def edge(src, dst, chord=None):
        flow = ZERO if chord is None else basis(chord)
        adj[src].append((dst, flow))
        adj[dst].append((src, minus(ZERO, flow)))
        edges.append((src, dst, chord))
    for t in range(3):
        for j in range(4):
            edge(4*t+j, 4*t+(j+1)%4, t if j==3 else None)
    for t in range(2):
        for j in columns[t]:
            edge(4*t+j,4*t+4+j, None if j==0 else 2+2*t+j)
    return adj, edges


def series(columns, flavors, order):
    adj, edges = graph(columns)
    circuits = defaultdict(list)
    # A nontrivial permutation cycle has sign minus including all hopping signs.
    for root in range(12):
        def walk(v, mask, flow):
            for w, inc in adj[v]:
                if w == root and mask.bit_count() >= 2:
                    circuits[root].append((mask, mask.bit_count(), plus(flow,inc)))
                if w > root and not mask & 1<<w:
                    walk(w, mask|1<<w, plus(flow,inc))
        walk(root, 1<<root, ZERO)

    @lru_cache(None)
    def det(mask):
        if not mask:
            return {(0,ZERO):1}
        bit = mask & -mask
        out = Counter(det(mask ^ bit))
        for used, degree, angle in circuits[bit.bit_length()-1]:
            if used & mask == used:
                for (n, m), coeff in det(mask ^ used).items():
                    out[n+degree,plus(m,angle)] -= coeff
        return {k:v for k,v in out.items() if v}

    tagged = Counter()
    def open_paths(v, mask, angle):
        if v == 2:
            for (d,m),c in det(FULL^mask).items():
                tagged[mask.bit_count()-1+d,plus(angle,m)] += c
            return
        for w, inc in adj[v]:
            if not mask & 1<<w:
                open_paths(w, mask|1<<w, plus(angle,inc))
    open_paths(0,1,ZERO)
    poly = [(d,m,c) for (d,m),c in det(FULL).items() if d]
    # Complete each chord assignment by its unique divergence-free tree flows.
    tree = [[] for _ in range(12)]
    for s,t,j in edges:
        if j is None:
            tree[s].append(t)
            tree[t].append(s)
    route = [(0,-1)]
    for vertex,parent in route:
        route.extend((v,vertex) for v in tree[vertex] if v!=parent)
    @lru_cache(None)
    def cost(m):
        balance = [0]*12
        length = 0
        for s,t,j in edges:
            if j is not None:
                balance[s] += m[j]
                balance[t] -= m[j]
                length += abs(m[j])
        for v,p in reversed(route[1:]):
            length += abs(balance[v])
            balance[p] += balance[v]
        return length

    @lru_cache(None)
    def power(s, n, m):
        if n == 0:
            return int(m==ZERO)
        if n < cost(m) or n%2:
            return 0
        total=0
        for d,k,c in poly:
            if d<=n:
                total -= (n+(s-1)*d)*c*power(s,n-d,minus(m,k))
        value,remainder=divmod(total,n)
        assert remainder == 0
        return value

    def tag_coef(n,m):
        return sum(c*power(flavors+1,n-d,minus(m,k)) for (d,k),c in tagged.items() if c and d<=n)

    def divide(nums, denominator):
        # Integers twice the response coefficient; the sine normalization is 1/2.
        out=[]
        for n,num in enumerate(nums):
            out.append(num-sum(denominator[j]*out[n-j] for j in range(1,n+1)))
        return {str(j): value/2 for j,value in enumerate(out) if value}

    degrees=range(order+1)
    norm=[power(flavors,n,ZERO) for n in degrees]
    result={}
    for l in (1,2):
        side=basis(l)
        flux=[power(flavors,n,minus(basis(0),side))-power(flavors,n,plus(basis(0),side)) for n in degrees]
        result["flux_0"+str(l)]=divide(flux,norm)
        for name, arm in (("straight",ZERO),("unwired",basis(0))):
            if name=="unwired" and l==1:
                continue
            num=[tag_coef(n,minus(side,arm))-tag_coef(n,minus(minus(ZERO,side),arm)) for n in degrees]
            result[name+"_arm_flux"+str(l)]=divide(num,norm)
    return result


def run():
    full=([0,1,2],[0,1,2])
    order=24
    two=series(full,2,order)
    one=series(full,1,20)
    three=series(full,3,20)
    cut=series(([0,1,2],[0,2]),2,20)
    assert not any(one.values())
    assert two["flux_02"]["20"]==3 and three["flux_02"]["20"]==12
    assert two["straight_arm_flux2"]["18"]==-1.5 and three["straight_arm_flux2"]["18"]==-4
    assert not two["unwired_arm_flux2"]
    assert not cut["flux_02"] and not cut["straight_arm_flux2"]
    return {"three_bridge_N2_max_order":order, "three_bridges_N2":two,
            "other_max_order":20, "three_bridges_N1":one,"three_bridges_N3":three,
            "N2_only_two_columns_across_final_cut":cut}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    res=run()
    target=HERE/"independent_results.json"
    if args.check:
        if json.loads(target.read_text(encoding="utf8"))!=res:
            raise SystemExit("3395 independent results mismatch")
        print("3395 independent OK")
    else:
        target.write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")
