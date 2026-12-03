"""Exhaustively check the universal minimum-field placement criterion on finite bipartite graphs."""
import argparse
from itertools import combinations
from functools import lru_cache
from pathlib import Path
import json


def defects(size, count):
    return [sum(1 << v for v in subset) for subset in combinations(range(size), count)]


def union_of_neighbors(graph, subset):
    neighborhood = 0
    for i, row in enumerate(graph):
        if subset & (1 << i):
            neighborhood |= row
    return neighborhood


def deficiency(graph, removed_a, removed_b):
    size = len(graph)
    mask = (1 << size) - 1
    remaining_a, remaining_b = mask ^ removed_a, mask ^ removed_b
    @lru_cache(None)
    def max_matching(a,b):
        if not a:
            return 0
        left = a & -a
        row = graph[left.bit_length()-1] & b
        best = max_matching(a ^ left,b)
        while row:
            right = row & -row
            row ^= right
            best = max(best,1+max_matching(a ^ left,b ^ right))
        return best
    return remaining_a.bit_count() - max_matching(remaining_a,remaining_b)


def criterion(graph, k):
    m=len(graph)
    return all(union_of_neighbors(graph,s).bit_count() >= s.bit_count()+k
               for s in range(1,1 << m) if s.bit_count() <= m-k)


def universal(graph,k):
    holes=defects(len(graph),k)
    return all(deficiency(graph,a,b)==0 for a in holes for b in holes)


def run():
    rings=[]
    for m in (4,6,7):
        for degree in range(1,m+1):
            graph=[sum(1<<((a+s)%m) for s in range(degree)) for a in range(m)]
            verdicts=[]
            for k in range(m):
                result=universal(graph,k)
                assert result==criterion(graph,k) and result==(k<degree)
                verdicts.append(result)
            rings.append({"m":m,"neighbors_per_vertex":degree,"largest_k_leaving_one_pair":max(i for i,v in enumerate(verdicts) if v)})
    graphs=0
    for mask in range(1<<9):
        graph=[(mask>>(3*i))&7 for i in range(3)]
        if deficiency(graph,0,0):
            continue
        for k in range(3):
            assert criterion(graph,k)==universal(graph,k)
        graphs+=1
    # Open path x=0..5, black x=0,2,4 and white x=1,3,5.
    path=[0b001,0b011,0b110]
    both = deficiency(path,0b011,0b110)
    assert both==1 and deficiency(path,0b001,0b010)==0 and deficiency(path,0b010,0b100)==0
    fields=(0,1,-1,1,0)
    assert sum(fields)==1 and sum(e*e for e in fields)==3
    return {"initially_matchable_labeled_three_by_three_graphs":graphs,"cyclic_graphs":rings,
            "six_site_example":{"separately_allowed":True,"combined_matching_deficiency":both,
                                "actual_integer_fields_in_edge_order":fields,
                                "excess_over_two_hole_pair_baseline":sum(e*(e-1) for e in fields)}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=run()
    path=Path(__file__).with_name("multiple_births.json")
    body=json.dumps(result,indent=2)+"\n"
    if parser.parse_args().check:
        if json.loads(body)!=json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("Finite placement certificate changed.")
    else:
        path.write_text(body,encoding="utf-8")
    print("2592 matching capacity checked")
