"""Energy-paid relative orientations; finite exchangeability checked by exact sampling."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
import hashlib
import json
from math import comb
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent

def pulse(state):
    parent,child,store,packet=state
    if child==0 and store==0:
        return (parent, parent if packet==0 else -parent, packet, 0)
    if packet==0 and ((child==parent and store==0) or (child==-parent and store==1)):
        return (parent,0,0,store)
    return state

def mirror(state):
    parent,child,store,packet=state
    return (-parent,-child,store,packet)

def quartet_types(n,positive):
    table=Counter()
    for j in range(5):
        if 0<=j<=positive and 0<=4-j<=n-positive:
            table[min(j,4-j)]+=F(comb(positive,j)*comb(n-positive,4-j),comb(n,4))
    return [table[j] for j in range(3)]

def main():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    old=json.loads((HERE/cfg["inventory_calibration"]).read_bytes())
    gap=json.loads((HERE/cfg["inventory_recipe"]).read_bytes())["stop_gap"]
    all_states=list(product((-1,1),(-1,0,1),(0,1),(0,1)))
    assert len(set(map(pulse,all_states)))==len(all_states)
    for s in all_states:
        assert pulse(pulse(s))==s and sum(pulse(s)[2:])==sum(s[2:])
        assert pulse(mirror(s))==mirror(pulse(s))
    report={}
    for case in cfg["cases"]:
        obj=old[case]
        a=F(obj["one_gap_absorption_release"][0])
        r=F(obj["two_gap_odds"])
        b=r*(1-2*a)/(1-r)
        h2=6*b
        h1=4*a-2*h2
        weights=(1-h1-h2,h1,h2)
        joint=Counter()
        for count,weight in enumerate(weights):
            for indices in combinations(range(4),count):
                for s in (-1,1):
                    out=[pulse((s,0,0,int(i in indices))) for i in range(4)]
                    assert sum(step[2] for step in out)==count and all(step[3]==0 for step in out)
                    word=tuple(step[1] for step in out)
                    joint[word]+=weight/(2*comb(4,count))
        def moment(sites):
            from math import prod
            return sum(p*prod(word[i] for i in sites) for word,p in joint.items())
        c2=moment((0,1))
        c4=moment((0,1,2,3))
        assert all(moment(pair)==c2 for pair in combinations(range(4),2))
        assert moment((0,))==moment((0,1,2))==0
        assert c2==1-4*a+4*b and c4==1-2*h1
        assert weights[2]==sum(prob for w,prob in joint.items() if w.count(1)==2)
        assert all(F(1,16)*(1+c2*sum(w[i]*w[j] for i,j in combinations(range(4),2))
                              +c4*w[0]*w[1]*w[2]*w[3])==p for w,p in joint.items())
        # Witness for six exchangeable outputs (first case) and four (second case).
        if case==cfg["cases"][0]:
            n=6
            ext=[F(1,21)*x+F(20,21)*y for x,y in zip(quartet_types(n,0),quartet_types(n,3))]
        else:
            n=4
            ext=[sum(weights[k]*quartet_types(n,k)[j] for k in range(3)) for j in range(3)]
        assert ext==list(weights)
        max_next=max(quartet_types(n+1,i)[2] for i in range(n+2))
        assert max_next<weights[2]
        # Same rule in two generations, independently paid sibling preparations at each split.
        # Conditional on each child sign, a grandchild multiplies it by a fresh edge multiplier.
        edge_mean=1-2*a
        multiplier=Counter({1:1-a,-1:a})
        cousins=sum(p*w[0]*w[1]*t*u*pt*pu for w,p in joint.items()
                    for t,pt in multiplier.items() for u,pu in multiplier.items())
        assert cousins==c2*edge_mean**2
        report[case]=dict(high_packet_count_weights=list(map(str,weights)),
                          pair_handedness=str(c2), signs_differ=str((1-c2)/2),four_signs_product=str(c4),
                          edge_alignment=str(edge_mean),first_cousin_pair=str(cousins),
                          mean_energy_in_four_descendant_stores_J=float(4*a)*gap,
                          maximal_exchangeable_extension=n, balanced_quartet_fraction=str(weights[2]),
                          next_size_max_balanced_fraction=str(max_next),
                          total_variation_gap_at_least=str(weights[2]-max_next))
    return report

if __name__=="__main__":
    out=HERE/"results.json"
    result=main()
    if "--check" in sys.argv:
        assert result==json.loads(out.read_bytes())
    else:
        with out.open("x",encoding="utf8") as f:
            json.dump(result,f,indent=2)
            f.write("\n")
    print("2104 paid recursive orientations and exact size bounds",hashlib.sha256(out.read_bytes()).hexdigest()[:12])
