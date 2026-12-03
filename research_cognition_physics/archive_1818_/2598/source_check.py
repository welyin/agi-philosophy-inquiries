"""Audit exact rank and source-phase cancellation for the 72 finite transfers."""
import argparse
from fractions import Fraction
import itertools
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
P=list(itertools.product(range(3),repeat=2))


def rank(rows):
    a=[list(map(Fraction,row)) for row in rows]
    n=0
    for j in range(len(a[0])):
        pivot=next((i for i in range(n,len(a)) if a[i][j]),None)
        if pivot is None:
            continue
        a[n],a[pivot]=a[pivot],a[n]
        a[n]=[v/a[n][j] for v in a[n]]
        for i in range(n+1,len(a)):
            value=a[i][j]
            if value:
                a[i]=[x-value*y for x,y in zip(a[i],a[n])]
        n+=1
    return n


def run():
    rows=[]
    rectangle={}
    for axis in (0,1):
        starts=[p for p in P if p[axis]<2]
        for a,c in itertools.product(starts,repeat=2):
            after=lambda v:tuple(x+int(k==axis) for k,x in enumerate(v))
            row=[0]*22
            row[P.index(after(a))]=1
            row[P.index(a)]=-1
            row[9+P.index(after(c))]=-1
            row[9+P.index(c)]=1
            cat=2*a[axis]+c[axis]
            row[18+cat]=1
            rows.append(row)
            if axis==0 and a[1]==c[1]==0:
                rectangle[cat]=row
    projected=rank([r[:18] for r in rows])
    full=rank(rows)
    diff=[rectangle[0][i]-rectangle[1][i]-rectangle[2][i]+rectangle[3][i] for i in range(22)]
    assert projected==14 and full==15 and diff==[0]*18+[1,-1,-1,1]
    source_axes=[[int(k==18+j) for k in range(22)] for j in (0,1,2)]
    assert rank(rows+source_axes)==18
    return {"known_source_rank":projected,"unknown_four_final_levels_rank":full,"unknowns":22,
            "unresolved_after_complete_raw_exchange_table":22-full,
            "unresolved_after_three_independent_source_phases":22-rank(rows+source_axes),
            "four_readout_ratio_source_powers":diff[18:]}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=run()
    path=ROOT/"source_results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8"))!=result:
            raise SystemExit("2598 source rank changed")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2598 source ranks 14/15/18")
