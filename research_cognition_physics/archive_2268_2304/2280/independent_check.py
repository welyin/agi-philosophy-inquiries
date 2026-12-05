"""Independently challenge the two spatial addresses using a borrowed spin singlet."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations, product
import json
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EDGES = list(combinations(range(4), 2))


def exchange(array, n, a, b):
    # Columns carry any additional external indices, including an untouched partner.
    return array.reshape([2]*n+[-1]).swapaxes(a, b).reshape(2**n, -1)


def native_code():
    spec = spec_from_file_location("original_singlet_code", HERE.parent/"../archive_2198_2240/2229"/"check.py")
    src = module_from_spec(spec)
    spec.loader.exec_module(src)
    return src.material()[0]


def route_heat():
    pe = F(1, 4)
    table = [F(0)]*3
    for bits in product(range(2), repeat=4):
        excitation = pe+(1-2*pe)*F(bits[0]!=bits[1], 4)
        up = (1-pe)*excitation
        down = pe*(1-excitation)
        for j, p in enumerate((down, 1-down-up, up)):
            table[j] += p/16
    assert table == [F(11,64), F(19,32), F(15,64)]
    return table


def run():
    code = native_code()
    eyes = np.eye(16)
    singlet = np.array([0, 1, -1, 0], float)/np.sqrt(2)
    encoding = np.kron(eyes, singlet[:, None])
    weights = [F(n,40) for n in [7,3,1,5,5,19]]
    opposite = [EDGES.index(tuple(j for j in range(4) if j not in e)) for e in EDGES]
    wrong = [[F(0) for _ in EDGES] for _ in EDGES]
    detection = set()
    conditional_reject = F(0)
    for i, e in enumerate(EDGES):
        j = opposite[i]
        cross = min(weights[i], weights[j])
        wrong[i][j], wrong[i][i] = cross, weights[i]-cross
        np.testing.assert_allclose(exchange(code, 4, *e), exchange(code,4,*EDGES[j]), atol=1e-13)
        for l, f in enumerate(EDGES):
            choi_overlap = abs(np.trace(exchange(code,4,*e).T @ exchange(code,4,*f))/2)**2
            np.testing.assert_allclose(choi_overlap, 1 if l in (i,j) else 0.25, atol=1e-13)
            failures = []
            directed = []
            for site in range(4):
                start = exchange(encoding,6,site,4)
                forward = exchange(start,6,*f)
                verified_inverse = exchange(forward,6,*e)
                back = exchange(verified_inverse,6,site,4)
                keep = encoding.T @ back
                moved = e!=f and site in set(e+f)
                detection_rate = F(3,4) if moved else F(0)
                np.testing.assert_allclose(keep.T @ keep,
                                           (1-float(detection_rate))*eyes, atol=1e-13)
                if e==f:
                    np.testing.assert_allclose(back, encoding, atol=1e-13)
                failures.append(detection_rate)
                if site in e:
                    directed.append(detection_rate)
            mean_reject = sum(failures)/4
            detection.add((len(set(e)&set(f)), str(mean_reject), str(sum(directed)/2)))
            conditional_reject += wrong[i][l]*mean_reject

    assert list(map(sum, wrong))==weights
    assert list(map(sum, zip(*wrong)))==weights
    hidden = sum(wrong[i][opposite[i]] for i in range(6))
    heat = route_heat()
    hit = heat[0]+heat[2]
    assert (hidden, conditional_reject, hit*conditional_reject)==(F(11,20), F(33,80), F(429,2560))
    assert detection == {(2,"0","0"), (1,"9/16","3/4"), (0,"3/4","3/4")}
    # A true root-derived 4-spin code and a still-available *same-root* singlet.
    root_loaded = F(5,9)*F(1,6)
    return {"round":2280, "edges_one_based":[[a+1,b+1] for a,b in EDGES],
            "heat_down_zero_up":list(map(str,heat)), "trigger_per_loaded":str(hit),
            "opposite_only_joint_heat_address_by_actual_gate_address":
                [[str(p) for p in row] for row in wrong],
            "both_address_marginals":list(map(str,weights)),
            "unchallenged_logical_choi_overlap_opposite_adjacent":["1","1/4"],
            "max_undetectable_wrong_given_trigger":str(hidden),
            "common_endpoints_random_site_reject_known_heat_endpoint_reject":sorted(detection),
            "false_implementation_reject_given_trigger":str(conditional_reject),
            "false_implementation_reject_per_loaded":str(hit*conditional_reject),
            "genuine_reject_per_loaded":"0",
            "one_registered_source_route": {"root_to_4spin_business_plus_four_singlets":str(root_loaded),
                 "false_reject_per_original_16_leaf_if_thermal_and_routes_already_ready":
                     str(root_loaded*hit*conditional_reject)}}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    output=(json.dumps(run(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        if output!=path.read_bytes():
            raise SystemExit("2280 independent data mismatch")
    else:
        path.write_bytes(output)
    print("2280 independent",sha256(output).hexdigest()[:12])
