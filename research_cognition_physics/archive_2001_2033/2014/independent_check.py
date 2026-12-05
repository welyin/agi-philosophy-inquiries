"""Two isospectral thermal edges and a finite, reversible two-frequency carrier."""

import argparse
from collections import Counter
from fractions import Fraction as F
import hashlib
from itertools import product
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
# i=2: symmetric six; i=1: antisymmetric three. Right holds the conjugate.
DIM = {2:6, 1:3}
MULT = {"matched":{(2,2):2,(1,1):4},
        "crossed":{(2,2):1,(2,1):2,(1,2):2}}


def swap(x, axes, low, high):
    old = tuple(x[a] for a in axes)
    target = high if old == low else low if old == high else old
    out = list(x)
    for a, value in zip(axes,target):
        out[a] = value
    return tuple(out)


def steps(i,j,converter):
    # State = (low oscillator, high oscillator, courier, low pump, work cell).
    ops = [lambda v:swap(v,(0,3),(0,2),(1,2-i)),
           lambda v:swap(v,(0,2),(1,0),(0,i))]
    if converter:
        other = 3-j
        ops.append(lambda v:swap(v,(2,4),(other,1),(j,1+other-j)))
    ops.append(lambda v:swap(v,(1,2),(0,j),(1,0)))
    return ops


def energy(v,i,j):
    l,h,carrier,pump,work = v
    return l*i + h*j + carrier + pump + work


def trial(i,j,converter):
    start = (0,0,0,2,1)
    actions = steps(i,j,converter)
    for v in product(range(2),range(2),range(3),range(3),range(3)):
        for op in actions:
            dst = op(v)
            assert op(dst) == v and energy(v,i,j) == energy(dst,i,j)
    v = start
    for op in actions:
        v = op(v)
    end = v
    for op in reversed(actions):
        v = op(v)
    assert v == start
    assert end[0] == 0 and end[3] == 2-i
    assert end[1] == (converter or i == j)
    assert end[4] == 1 + (i-j if converter else 0)
    return end


def average(counts,val):
    return sum(p*val(k) for k,p in counts.items())/sum(counts.values())


def tidy_hist(values):
    return {str(k):str(F(v)) for k,v in sorted(values.items())}


def calculate():
    stock = {}
    complete_spectra = []
    for name, table in MULT.items():
        matter = {pair:copies*DIM[pair[0]]*DIM[pair[1]] for pair,copies in table.items()}
        size = sum(matter.values())
        assert size == 108
        probs = {k:F(v,size) for k,v in matter.items()}
        left, right, compensation, total = Counter(),Counter(),Counter(),Counter()
        for (i,j), n in matter.items():
            left[i] += n
            right[j] += n
            compensation[4-i-j] += F(n,size)
            # Both oscillators (w,2w) are present on each side in both instruments.
            for bits in product(range(2), repeat=4):
                level = i+j+(4-i-j) + sum(x*y for x,y in zip(bits,(1,2,1,2)))
                total[level] += n
        assert left == right == {1:36,2:72}
        protocol = {}
        for adapt in (False,True):
            h,work,courier,full_end = Counter(),Counter(),Counter(),{}
            for (i,j), prob in probs.items():
                end = trial(i,j,adapt)
                h[end[1]] += prob
                work[end[4]-1] += prob
                courier[end[2]] += prob
                full_end[str((i,j))] = list(end)
            protocol["converted" if adapt else "direct"] = {
                "high_absorbed":str(h[1]),"remaining_courier_energy":tidy_hist(courier),
                "work_change":tidy_hist(work),"work_second_moment":str(average(work,lambda x:x*x)),
                "terminal_coordinates":full_end}
        stock[name] = {"sector_probabilities":{str(k):str(v) for k,v in probs.items()},
                       "two_local_marginals":tidy_hist({k:F(n,size) for k,n in left.items()}),
                       "static_compensation_histogram":tidy_hist(compensation),
                       "static_compensation_mean":str(average(compensation,lambda x:x)),
                       "protocols":protocol}
        complete_spectra.append(total)
    assert complete_spectra[0] == complete_spectra[1]
    assert stock["matched"]["protocols"]["converted"]["work_second_moment"]=="0"
    assert stock["crossed"]["protocols"]["converted"]["work_second_moment"]=="2/3"
    return {"same_complete_thermal_energy_multiplicities_in_w":dict(sorted(complete_spectra[0].items())),
            "edge_dimension":108,"physical_configurations_checked_per_elementary_gate":108,
            "conditional_instruments":stock,"example_dark_robust_lower_bound":str((F(1,2)-F(1,10))/(1-F(1,10)))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(),indent=2)+"\n").encode("utf-8")
    path = HERE/"independent_results.json"
    if args.check:
        if path.read_bytes() != data:
            raise SystemExit("2014 independent comparison differs")
    else:
        path.write_bytes(data)
    print("2014 independent",hashlib.sha256(data).hexdigest()[:12])
