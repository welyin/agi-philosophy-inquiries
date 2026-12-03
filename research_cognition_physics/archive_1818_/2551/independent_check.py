"""Recover unordered signed magnetic weights by recombining one colour singlet."""
import argparse
import cmath
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def trace(weights, angle):
    return sum(cmath.exp(1j*angle*n) for n in weights)/3


def solve():
    magnetic_charge, bound = 2, 5
    modulus = 2*bound+1
    theta = 2*math.pi/modulus
    inventory = [w for w in itertools.combinations_with_replacement(range(-bound, bound+1), 3)
                 if sum(w) == -magnetic_charge]
    traces = {w:trace(w, theta) for w in inventory}
    separation = min(abs(a-b) for a,b in itertools.combinations(traces.values(), 2))
    assert separation > 0.0
    for w, avg in traces.items():
        s = 3*avg
        determinant = cmath.exp(-1j*theta*magnetic_charge)
        for n in w:
            z = cmath.exp(1j*n*theta)
            assert abs(z**3-s*z**2+determinant*s.conjugate()*z-determinant) < 1e-12
        measured = avg+separation*(.21-.15j)
        assert min(traces, key=lambda k:abs(measured-traces[k])) == w
    examples = ((-1,-1,0), (-2,0,0))
    data=[]
    for w in examples:
        row={}
        for label,angle in (("quarter",math.pi/2),("half", math.pi),("grid",theta)):
            value=trace(w,angle)
            row[label]=[round(value.real,9), round(value.imag,9)]
        row["weights"]=list(w)
        data.append(row)
    alias=(-1-modulus,-1+modulus,0)
    assert abs(trace(examples[0],theta)-trace(alias,theta)) < 1e-12
    assert sum(alias)==sum(examples[0])
    # On a common flat two-path isometry the old singlet need not be projected:
    # the off-diagonal path element equals trace(U)/3 after tracing both ends.
    return {"magnetic_charge":magnetic_charge, "absolute_weight_bound":bound,
            "candidate_count":len(inventory), "minimal_trace_distance":round(separation,9),
            "maximal_open_error_radius":round(separation/2,9),
            "two_candidates":data, "exact_alias_outside_bound":list(alias)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    raw=(json.dumps(solve(), indent=2)+"\n").encode()
    file=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert file.read_bytes()==raw
        print("2551 independent",hashlib.sha256(raw).hexdigest()[:12])
    else:
        file.write_bytes(raw)
