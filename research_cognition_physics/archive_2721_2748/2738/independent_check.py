"""Clip actual polygons and recover the unidentified area term from marginals."""
import argparse
from collections import Counter
from fractions import Fraction as F
import hashlib
import itertools
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
WORDS = tuple(itertools.product(range(2),repeat=3))
SIG = [(-1)**sum(w) for w in WORDS]


def polygon_area(i,j,k,u):
    a,b,c = F(1+i),F(1+j),2+k*u
    points = [(F(0),F(0)),(a,F(0)),(a,b),(F(0),b)]
    clipped = []
    for p,q in zip(points,points[1:]+points[:1]):
        s,t = sum(p)-c,sum(q)-c
        if s<=0:
            clipped.append(p)
        if s*t<0:
            weight = s/(s-t)
            clipped.append(tuple(x+weight*(y-x) for x,y in zip(p,q)))
    cross = [p[0]*q[1]-q[0]*p[1] for p,q in zip(clipped,clipped[1:]+clipped[:1])]
    return abs(sum(cross))/2


def pair_data(prob):
    return [[sum(p for w,p in zip(WORDS,prob) if (w[i],w[j])==v)
             for v in itertools.product(range(2),repeat=2)]
            for i,j in itertools.combinations(range(3),2)]


def mean(prob,area):
    return sum(p*a for p,a in zip(prob,area))


def run():
    even = [F(s==1,4) for s in SIG]
    odd = [F(s==-1,4) for s in SIG]
    assert pair_data(even)==pair_data(odd)
    checks = 0
    for n in range(-16,17):
        u = F(n,16)
        area = [polygon_area(*w,u) for w in WORDS]
        coef = sum(s*a for s,a in zip(SIG,area))/8
        assert coef == -max(F(0),u)**2/16
        assert mean(odd,area)-mean(even,area)==max(F(0),u)**2/8
        # For strictly nonuniform margins, find both feasible extremes at fixed pairs.
        prob = [F(x,36) for x in range(1,9)]
        lo = -min(p for s,p in zip(SIG,prob) if s>0)
        hi = min(p for s,p in zip(SIG,prob) if s<0)
        ends = [[p+t*s for p,s in zip(prob,SIG)] for t in (lo,hi)]
        assert pair_data(ends[0])==pair_data(ends[1])
        assert abs(mean(ends[0],area)-mean(ends[1],area))<=2*abs(coef)
        if u>0:
            assert abs(mean(ends[0],area)-mean(ends[1],area))<2*abs(coef)
        checks+=1
    def hist(prob,area):
        counts = Counter()
        for a,p in zip(area,prob):
            counts[a]+=p
        return counts
    area = [polygon_area(*w,F(1)) for w in WORDS]
    h1,h2 = hist(even,area),hist(odd,area)
    tv = sum(abs(h1[a]-h2[a]) for a in set(h1)|set(h2))/2
    assert tv==F(3,4)
    return {"round":2738,"independent_exact_polygon_and_marginal_settings":checks,
            "unit_areas":[str(x) for x in area],"mean_even":str(mean(even,area)),
            "mean_odd":str(mean(odd,area)),"histogram_tv":str(tv),
            "worst_best_prediction_radius":"1/16"}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    opt=ap.parse_args()
    data=(json.dumps(run(),indent=2)+"\n").encode()
    p=HERE/"independent_results.json"
    if opt.check:
        assert p.read_bytes()==data
    else:
        with p.open("xb") as out:
            out.write(data)
    print("2738 independent verified",hashlib.sha256(data).hexdigest()[:12])


if __name__=="__main__":
    main()
