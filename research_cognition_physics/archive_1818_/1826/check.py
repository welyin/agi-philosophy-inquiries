"""Reconstruct a correlated stream of material input labels from its area history."""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import runpy
import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
REVERSE = F(CFG["reverse_probability_given_ground_and_six"])
KEEP = 1-REVERSE


def word_probability(area, source):
    value, last = F(1), 0
    for z, r in zip(area, source):
        chance_six = F(1) if r else last*KEEP
        value *= chance_six if z else 1-chance_six
        last = z
    return value


def matrix_pair(length):
    # Append the local columns on a prefix of actual observed areas.
    direct, undo = np.ones((1, 1)), np.ones((1, 1))
    local = (np.eye(2), np.array([[float(REVERSE),0.], [float(KEEP),1.]]))
    inv_local = (np.eye(2), np.array([[float(1/REVERSE),0.], [-float(KEEP/REVERSE),1.]]))
    for _ in range(length):
        d, u = np.zeros((2*len(direct),2*len(direct))), np.zeros((2*len(undo),2*len(undo)))
        for z in range(len(direct)):
            d[2*z:2*z+2] = np.kron(direct[z:z+1], local[z%2])
            u[:, 2*z:2*z+2] = np.kron(undo[:,z:z+1], inv_local[z%2])
        direct, undo = d, u
    return direct, undo


def prefix_stats(distribution, k):
    no_one, six, joint = F(0), F(0), {}
    for word, prob in distribution.items():
        prefix = word[:k]
        if 1 in prefix:
            six += prob*KEEP**prefix[::-1].index(1)
        else:
            no_one += prob
        for area in product((0,1), repeat=k):
            joint[area] = joint.get(area,F(0)) + prob*word_probability(area, prefix)
    return no_one, six, joint


def run():
    old = runpy.run_path(str(HERE / CFG["carrier"]))
    _, w, permutations, _ = old["carrier"]()
    projector = w @ w.conj().T
    twirl = np.mean(permutations @ projector @ permutations.conj().transpose(0,2,1), axis=0)
    np.testing.assert_allclose(twirl, float(REVERSE)*np.eye(5), atol=3e-12)
    assert json.loads((HERE / CFG["previous_contact"]).read_bytes())["compatible_bath_probability"] == "2/7"
    q, eps = F(CFG["excited_probability"]), F(CFG["three_label_perturbation"])
    iid = {v:q**sum(v)*(1-q)**(3-sum(v)) for v in product((0,1), repeat=3)}
    corr = {v:p+(eps*(-1)**(v[0]+v[2]) if v[1] else 0) for v,p in iid.items()}
    assert min(corr.values())>0 and sum(corr.values())==1
    assert all(sum(p*v[k] for v,p in corr.items())==q for k in range(3))
    for k in range(1,4):
        a1,b1,h1 = prefix_stats(iid,k)
        a2,b2,h2 = prefix_stats(corr,k)
        assert (a1,b1)==(a2,b2)
    difference = sum(h2[v]-h1[v] for v in h1 if v[0] and v[2])
    assert difference==REVERSE*eps
    factors = {}
    for k in range(1, CFG["enumerate_through_length"]+1):
        forward, undo = matrix_pair(k)
        np.testing.assert_allclose(undo @ forward, np.eye(2**k), atol=1e-12)
        np.testing.assert_allclose(forward.sum(axis=0), 1, atol=3e-15)
        words = list(product((0,1), repeat=k))
        descents = [sum(a>b for a,b in zip(v,v[1:])) for v in words]
        np.testing.assert_allclose(abs(undo).sum(axis=0), [4**s for s in descents], atol=4e-13)
        diameter = max(abs(undo[:,i:i+1]-undo).sum(axis=0).max() for i in range(2**k))
        m=k//2
        sharp = F(4**m) if k%2 else F(4**m+4**(m-1), 2)
        assert abs(diameter/2-float(sharp))<1e-12
        factors[str(k)] = str(sharp)
    return dict(unknown_partner_single_time_statistics=["all_zero_prefix_probability",
                "expected_three_fifths_to_trailing_zero_count_after_a_one"],
                same_finite_prefix_marginals=3, source_joint_TV=str(2*eps),
                original_joint_area_1_and_3=str(sum(h1[v] for v in h1 if v[0] and v[2])),
                held_out_area_joint_probability_change=str(difference),
                exact_TV_condition_numbers=factors, single_contact_permutations=len(permutations))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    target = HERE / "results.json"
    if args.check:
        if result != json.loads(target.read_bytes()):
            raise ValueError("Sector records or inverse condition number changed")
    else:
        with target.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(result, indent=2)+"\n")
    print("1826 PASS", sha256(target.read_bytes()).hexdigest()[:12])
