"""Unit transfers with convex link work. Primal feasibility and dual optimality are checked."""
import argparse
import hashlib
import heapq
import importlib
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent


def verify_pair_supply():
    seeds = HERE.parents[2]/"猜想"/"知行闭环的分化与物质生成猜想"/"闭环分化验证"
    sys.path.insert(0,str(seeds))
    try:
        encoder = importlib.import_module("quantum_recursive_ports").ENCODE
    finally:
        sys.path.pop(0)
    basis = np.array([[1,1],[1j,-1j]])/math.sqrt(2)
    # A charged leaf first produces C,N; the N produces a second opposite pair.
    three = np.kron(np.eye(2),encoder) @ encoder
    for index in (0,1):
        v, other = basis[:,index], basis[:,1-index]
        assert np.allclose(encoder@v, np.kron(v,other),atol=1e-13)
        assert np.allclose(three@v, np.kron(v,np.kron(other,v)),atol=1e-13)


def cubic_graph(side):
    sites = side**3
    neighbors = [[] for _ in range(sites)]
    tails, heads = [], []
    for coord in np.ndindex((side,)*3):
        source = int(np.ravel_multi_index(coord,(side,)*3))
        for axis in range(3):
            step = list(coord)
            step[axis] = (step[axis]+1) % side
            target = int(np.ravel_multi_index(step,(side,)*3))
            edge = len(tails)
            tails.append(source)
            heads.append(target)
            neighbors[source].append((target,edge,1))
            neighbors[target].append((source,edge,-1))
    return neighbors, np.array(tails), np.array(heads)


def laplace_eigenvalues(side):
    part = 4*np.sin(math.pi*np.arange(side)/side)**2
    return part[:,None,None]+part[None,:,None]+part[None,None,:]


def inverse_spectrum(side):
    lap = laplace_eigenvalues(side)
    inv = np.zeros_like(lap)
    np.divide(1,lap,out=inv,where=lap>0)
    return inv


def optimal_deposits(side, destination, counts):
    graph, tails, heads = cubic_graph(side)
    target = int(np.ravel_multi_index(destination,(side,)*3))
    num_vertices = len(graph)
    flux = [0]*len(tails)
    price = [0]*num_vertices
    charge = np.zeros(num_vertices,dtype=int)
    unit_div = np.zeros_like(charge)
    unit_div[0], unit_div[target] = 1,-1
    peak = energy2 = hops = 0
    rows = []
    green = np.fft.ifftn(inverse_spectrum(side)).real
    relaxed = float(green[0,0,0]-green[tuple(destination)])
    for amount in range(1,max(counts)+1):
        distance = [math.inf]*num_vertices
        distance[0] = 0
        previous = [None]*num_vertices
        queue = [(0,0)]
        while queue:
            d, u = heapq.heappop(queue)
            if d != distance[u]:
                continue
            for v,e,sign in graph[u]:
                reduced = 1 + 2*sign*flux[e] + price[u]-price[v]
                assert reduced >= 0
                candidate = d+reduced
                if candidate < distance[v]:
                    distance[v] = candidate
                    previous[v] = u,e,sign
                    heapq.heappush(queue,(candidate,v))
        price = [p+d for p,d in zip(price,distance)]
        path = []
        end = target
        while end:
            end,e,sign = previous[end]
            path.append((e,sign))
        for e,sign in reversed(path):
            energy2 += 1 + 2*sign*flux[e]
            flux[e] += sign
            charge[tails[e]] += sign
            charge[heads[e]] -= sign
            peak = max(peak,energy2)
            hops += 1
        assert np.array_equal(charge,amount*unit_div)
        if amount in counts:
            flow = np.asarray(flux)
            # No negative-cost residual cycle, even after accounting for all untraversed edges.
            dv = np.array(price)[tails]-np.array(price)[heads]
            assert np.all(1+2*flow+dv >= 0) and np.all(1-2*flow-dv >= 0)
            assert energy2 == int(flow@flow)
            bound = len(flow)/(8*amount**2)
            normalized = energy2/(2*amount**2)
            assert -1e-12 <= normalized-relaxed <= bound+1e-12
            rows.append(dict(pairs=amount,work=energy2/2,work_per_squared_count=round(normalized,10),
                        gap_over_relaxed=round(normalized-relaxed,10),uniform_rounding_bound=round(bound,10),
                        actual_hops=hops,peak_field_work=peak/2))
    return dict(sink=destination,relaxed=round(relaxed,10),exact=rows)


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    verify_pair_supply()
    side = cfg["exact_side"]
    cases = [optimal_deposits(side,d,cfg["paired_descendants_per_pole"]) for d in cfg["exact_sites"]]
    large = cfg["long_window_side"]
    count = cfg["long_window_counts"]
    green = np.fft.ifftn(inverse_spectrum(large)).real
    assert abs(green.sum()) < 1e-9
    lap_at_zero = 6*(green[0,0,0]-green[1,0,0])
    assert abs(lap_at_zero - (1-large**-3)) < 1e-10
    eps = 3*large**3/(8*count**2)
    force_rows = []
    for r in cfg["long_window_separations"]:
        step = float(green[r,0,0]-green[r+1,0,0])
        continuum = 1/(4*math.pi*r*(r+1))
        lower = math.floor((step-eps)/continuum*1e6)/1e6
        upper = math.ceil((step+eps)/continuum*1e6)/1e6
        force_rows.append(dict(r=r,finite_Green_step=round(step,11),
                interval_integer_step_over_continuum=[lower,upper]))
    return dict(exact_cases=cases,long_window_pairs=count,long_window_births=2*count-1,
                long_window_lower_bound_source_edge_capacity=(count+5)//6,
                long_window_uniform_error_per_squared_count=round(eps,12),force_rows=force_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    dest = HERE/"results.json"
    raw = (json.dumps(run(),indent=2)+"\n").encode()
    if parser.parse_args().check:
        if dest.read_bytes()!=raw:
            raise ValueError("integer flux certificates or force interval changed")
    else:
        dest.write_bytes(raw)
    print("2122 local integer flow and Coulomb window",hashlib.sha256(raw).hexdigest()[:12])
