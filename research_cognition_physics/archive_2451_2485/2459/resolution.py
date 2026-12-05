"""Check the timing-grid bound including merged and noncommuting pulse pairs."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np

from check import F, absolute_tail

HERE = Path(__file__).resolve().parent


def measured_terms(times, kicks, order):
    matrices = [np.eye(2)] + [np.zeros((2,2)) for _ in range(order)]
    for j in range(1,order+1):
        for seq in itertools.combinations(range(len(times)),j):
            nodes = [0.] + [times[i] for i in seq] + [1.]
            weight = math.prod(np.diff(nodes))
            kernel = np.eye(2)
            for i in seq:
                kernel = -kicks[i] @ kernel
            matrices[j] += weight*kernel
    return sum(np.linalg.det(np.column_stack((matrices[i][:,0],matrices[r-i][:,1])))
               for r in range(order+1) for i in range(r+1))


def calculate():
    budget, order, grid = F(1,2), 3, 5e-6
    b = float(budget)
    rng = np.random.default_rng(24590)
    merge_tests = 0
    for scale in (.2,.03,grid):
        for _ in range(12):
            times = np.sort(rng.uniform(.01,.99,6))
            times[2] = times[1] + min((times[3]-times[1])/4, scale/8)
            noise = rng.normal(size=(6,2,2))
            kicks = noise + noise.transpose(0,2,1)
            kicks *= b/sum(np.linalg.norm(a,2) for a in kicks)
            grid_times = np.round(times/scale)*scale
            grid_times = np.clip(grid_times,0,1)
            grouped = {}
            for node, kick in zip(grid_times,kicks):
                grouped[node] = grouped.get(node,np.zeros((2,2))) + kick
            merge_tests += int(len(grouped)<len(times))
            start = measured_terms(times,kicks,order)
            end = measured_terms(list(grouped),list(grouped.values()),order)
            actual_h = max(abs(times-grid_times))
            assert abs(start-end) <= 4*actual_h*b*math.exp(2*b)+1e-14
    assert merge_tests > 0
    tail = float(absolute_tail(budget,order,16))
    timing = 4*grid*b*math.exp(2*b)
    error = 2e-5
    return dict(round=2459,order=order,time_location_error=grid,moment_read_error=error,
                max_order_remainder=round(tail,15),time_bound=round(timing,15),
                combined_bound=round(tail+timing+error,15),checked_grids=36)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    replay = ap.parse_args().check
    result = calculate()
    out = HERE/"resolution_results.json"
    if out.exists() or replay:
        assert result == json.loads(out.read_bytes())
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2459 resolution",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
