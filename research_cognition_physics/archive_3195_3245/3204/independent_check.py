"""Causal and charge-transport bounds for the two physical hexagons."""
import argparse
from collections import deque
import importlib.util
from itertools import permutations
import json
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
path = HERE.parent/"3199"/"check.py"
spec = importlib.util.spec_from_file_location("original_packet",path)
packet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packet)
SOURCE = (0,5,7,72,73,3)
TARGET = (109,120,122,117,116,110)


def distances(start, neighbors):
    layers = {start:0}
    queue = deque([start])
    while queue:
        v = queue.popleft()
        for w in neighbors[v]:
            if w not in layers:
                layers[w]=layers[v]+1
                queue.append(w)
    return layers


def positive_tail(b, onset, x):
    k = onset
    term = comb(b+k-1,k)*x**k
    result = term
    while term > 1e-17:
        term *= x*(b+k)/(k+1)
        result += term
        k+=1
    return result


def calculate():
    _,_,edges,_ = packet.graph([2,2,2])
    link_graph = [{j for j,v in enumerate(edges) if j!=i and set(u)&set(v)}
                  for i,u in enumerate(edges)]
    assert all(len(x)==6 for x in link_graph)
    dist = [distances(e,link_graph) for e in SOURCE]
    matrix = [[row[e] for e in TARGET] for row in dist]
    depth_phase = max(min(row) for row in matrix)
    depth_receive = max(min(row) for row in zip(*matrix))
    best_match = min(max(matrix[i][j] for i,j in enumerate(perm)) for perm in permutations(range(6)))
    near = min(min(row) for row in matrix)
    onset = len(SOURCE)+near-1
    bounds = {str(x):round(positive_tail(len(TARGET),onset,x),12) for x in (0.1,0.2,0.3)}
    regions = [{v for i in loop for v in edges[i]} for loop in (SOURCE,TARGET)]
    counts=[]
    for vertices in regions:
        cut = [(i,j) for i,row in enumerate(link_graph) for j in row if i<j
               and len((set(edges[i])^set(edges[j])) & vertices)==1]
        counts.append(len(cut))
    return {"source_edges":SOURCE,"target_edges":TARGET,"pairwise_link_distances":matrix,
            "nearest":near,"depth_to_cover_source":depth_phase,"depth_to_reach_each_receiver":depth_receive,
            "max_distance_in_best_literal_matching":best_match,"minimum_nested_two_body_order":onset,
            "offdiagonal_trace_norm_majorants":bounds,"unit_exchange_currents_on_the_two_cuts":counts}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    actual=json.loads(json.dumps(calculate()))
    if args.check:
        assert actual==json.loads(Path(__file__).with_name("independent_results.json").read_bytes())
    else:
        print(json.dumps(actual,indent=2))
