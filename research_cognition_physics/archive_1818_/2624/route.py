"""Contract the physical eight positive endpoints and three duals on both extreme shells."""
from collections import defaultdict
from itertools import permutations, product
import json
from fractions import Fraction as F
from pathlib import Path


def eps(items):
    return {p:(-1)**sum(p[i]>p[j] for i in range(len(p)) for j in range(i+1,len(p)))
            for p in permutations(items)}


def verify(t,s):
    color=range(3)
    weak=(3,4)
    initial,final={},{}
    # Use unnormalized integer tensors; restore absolute normalization at the end.
    for (w,sw),(c,sc),a,b,v in product(eps(weak).items(),eps(color).items(),color,color,color):
        if a==b:
            continue
        for ys,sign in [((a,b),1),((b,a),-1)]:
            initial[w+(v,a,b)+c+ys+(v,)]=sw*sc*sign
    for (c,sc),(a,sa),(b,sb),(y,sy),v in product(eps(color).items(),eps(weak).items(),eps(weak).items(),eps(weak).items(),weak):
        final[c+a+(v,)+b+y+(v,)]=sc*sa*sb*sy
    ni,nf=sum(i*i for i in initial.values()),sum(j*j for j in final.values())
    def energy(word):
        return sum(x in weak for x in word[:8])+sum(y in color for y in word[8:])
    assert all(energy(k)==5 for tab in (initial,final) for k in tab)
    # Each K contributes sqrt(t*s) between any fixed input A-match and output B-match.
    moved=defaultdict(int)
    order=[5,6,7,3,4,2,0,1]
    for word,amp in initial.items():
        if (word[3],word[4],word[2])!=word[8:]:
            continue
        for a,b,v in product(weak,repeat=3):
            row=list(word[:8])
            row[3],row[4],row[2]=a,b,v
            out=tuple(row[j] for j in order)+(a,b,v)
            moved[out]+=amp
    receipt=sum(moved[k]*val for k,val in final.items())
    prob=F(receipt**2,ni*nf)*(t*s)**3
    assert prob==(6*t*s)**3/12
    return {"initial_nonzero_words":len(initial),"final_nonzero_words":len(final),
            "normalized_route_probability":str(prob), "total_energy_in_gap_units":5}


if __name__=="__main__":
    spec=json.loads((Path(__file__).parent/"inputs.json").read_text(encoding="utf-8"))
    print(json.dumps(verify(F(spec["t"]),F(spec["s"])),sort_keys=True))
