"""Enumerate all four-step simple cycles in the physical two-arm orbital basis."""
import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
BRIDGE = runpy.run_path(str(HERE.parent / "3221" / "check.py"))
STATES = list(product(range(4), range(4), range(4), range(7)))
IDS = {s: i for i, s in enumerate(STATES)}


def graph():
    neighbors = [[] for _ in STATES]
    edges = {}
    for i, s in enumerate(STATES):
        for axis in range(4):
            links = [(0, 1, 2, 3)] if axis < 3 else [(0, 1, 3, 4), (1, 2, 5, 6)]
            for left, right, plus, minus in links:
                if s[axis] not in (left, right):
                    continue
                for sign, target in ((1, plus), (-1, minus)):
                    new = list(s)
                    new[axis] = target
                    j = IDS[tuple(new)]
                    winding = sign if s[axis] == right else 0
                    parity = -1 if s[axis] == right else 1
                    edges[i, j] = (axis, winding, parity)
                    edges[j, i] = (axis, -winding, parity)
                    neighbors[i].append(j)
                    neighbors[j].append(i)
    return neighbors, edges


def census(neighbors, edges):
    counts = Counter()
    for a, adjacent in enumerate(neighbors):
        for b in adjacent:
            if b <= a:
                continue
            for c in neighbors[b]:
                if c <= a:
                    continue
                for d in neighbors[c]:
                    if d <= b or d not in adjacent:
                        continue
                    steps = [edges[u, v] for u, v in ((a,b),(b,c),(c,d),(d,a))]
                    axes = {axis for axis, _, _ in steps}
                    assert math.prod(sign for _, _, sign in steps) == 1
                    winding = [abs(sum(k for axis,k,_ in steps if axis == m)) for m in range(4)]
                    if len(axes) == 1:
                        assert max(winding) == 2 and sum(winding) == 2
                        key = "neutral_diamond" if 3 in axes else "arrow_diamond"
                    else:
                        assert len(axes) == 2 and sum(winding) == 0
                        key = "arrow_neutral_rectangle" if 3 in axes else "arrow_arrow_rectangle"
                    counts[key] += 1
    assert counts == {"arrow_diamond":336, "neutral_diamond":128,
                      "arrow_arrow_rectangle":1344, "arrow_neutral_rectangle":1536}
    return dict(sorted(counts.items()))


def matrix(edges, d, phases):
    h = np.diag(d.astype(complex))
    for (i,j), (axis, wind, sign) in edges.items():
        h[j,i] = sign*BRIDGE["ARM"]*np.exp(1j*wind*phases[axis == 3])
    assert np.array_equal(h, h.conj().T)
    return h


def evaluate():
    neighbors, edges = graph()
    counts = census(neighbors, edges)
    d = BRIDGE["diagonals"]("intact_two_dimers")
    trace = sum(d)
    trace2 = d @ d + len(edges)*BRIDGE["ARM"]**2
    phi0 = math.pi/4
    baseline = matrix(edges, d, (phi0,phi0))
    reference_square = baseline @ baseline
    outputs = {}
    tests = {"both_pi_over_3": (math.pi/3,math.pi/3),
             "neutral_only_pi_over_3": (phi0,math.pi/3),
             "mirror_at_fixed_shape": (-phi0,phi0)}
    for label,(arrow,neutral) in tests.items():
        h = matrix(edges, d, (arrow,neutral))
        measured_mean2 = np.vdot(h,h).real / len(d)
        assert math.isclose(measured_mean2,trace2/len(d),abs_tol=1e-9,rel_tol=0)
        assert math.isclose(h.trace().real,trace,abs_tol=1e-7)
        # Diagonals of H² are fixed. For adjacent i,j the graph has no triangles,
        # so H²_ij=(d_i+d_j)H_ij has a phase-independent norm too.
        square = h @ h
        nonadjacent = (baseline == 0) & ~np.eye(len(d),dtype=bool)
        change = np.sum(np.abs(square[nonadjacent])**2 -
                        np.abs(reference_square[nonadjacent])**2) / len(d)
        formula = 8*BRIDGE["ARM"]**4 / len(d) * (
            counts["arrow_diamond"]*(math.cos(2*arrow)-math.cos(2*phi0))
            + counts["neutral_diamond"]*(math.cos(2*neutral)-math.cos(2*phi0)))
        assert abs(change-formula)<2e-7
        outputs[label] = {"fourth_moment_change_per_state": round(formula,8),
                          "direct_matrix_check": round(change,6)}
    return {"round":3225, "dimension":len(d), "unoriented_edges":len(edges)//2,
            "simple_cycles_length_four":counts,
            "mean":round(trace/len(d),8),"second_raw_moment":round(trace2/len(d),8),
            "variance":round(trace2/len(d)-(trace/len(d))**2,8),
            "parameter_free_relative_change_neutral_only_over_both":round(128/464,10),
            "comparisons":outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    target = HERE / "independent_results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == result
        print("3225 independent complete cycle census and full spectrum moments OK")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
