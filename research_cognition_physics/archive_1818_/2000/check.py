"""Two operational uses of the same noisy feedback on the original birth tree."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
import hashlib
from itertools import product
import json
from math import prod
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def posterior_weights(words, records):
    """Joint probabilities of true frame parity and the actually received record."""
    buckets = defaultdict(lambda: [F(0), F(0)])
    for bits in words:
        for record, conditional_probability in records(bits):
            buckets[record][sum(bits)%2] += conditional_probability/len(words)
    assert sum(sum(v) for v in buckets.values()) == 1
    return buckets


def evaluate(buckets, rays, frame):
    bell = np.eye(2).ravel()/np.sqrt(2)
    identity = np.eye(2)
    trial_rates = []
    for change in (identity, frame):
        pair_after = np.kron(change,identity) @ bell
        bell_pass = abs(np.vdot(bell,pair_after))**2
        page_match = sum(np.trace((2*p/3) @ change @ p @ change.conj().T).real for p in rays)/3
        trial_rates.append([bell_pass, page_match])
    np.testing.assert_allclose(trial_rates, [[1,2/3],[0,0]],atol=1e-13)
    correct = sum(max(v) for v in buckets.values())
    bias = sum(abs(a-b) for a,b in buckets.values())
    assert correct == (1+bias)/2
    numerical = np.asarray([float(correct),float(1-correct)]) @ trial_rates
    np.testing.assert_allclose(numerical,[float(correct),float(2*correct/3)],atol=1e-13)
    return {"conditional_parity_TV":str(bias), "Bell_fidelity":str(correct),
            "trine_label_match":str(2*correct/3)}


def calculate(config):
    old = runpy.run_path(str(HERE/config["birth"]))
    code, _ = old["original"]()
    assert old["shape_tests"](code) == 1308
    previous = HERE/config["trine_inputs"]
    trine = runpy.run_path(str(HERE/config["trine"]))
    _, rays, _ = trine["born_ensemble"](previous.parent/json.loads(previous.read_bytes())["birth_program"])
    frame = old["J"]
    chains = [[[F(e) for e in row] for row in channel]
              for channel in config["leaf_channels_given_0_or_1"]]
    assert all(sum(row)==1 and all(v>=0 for v in row) for c in chains for row in c)
    tv = [sum(abs(a-b) for a,b in zip(*c))/2 for c in chains]
    words = list(product((0,1),repeat=len(chains)))
    observed = list(product(*(range(len(c[0])) for c in chains)))

    def independent(bits):
        for record in observed:
            yield record, prod(c[b][y] for c,b,y in zip(chains,bits,record))

    distinct = evaluate(posterior_weights(words,independent),rays,frame)
    assert F(distinct["conditional_parity_TV"]) == prod(tv)

    q = F(config["four_binary_link_error"])
    assert len(chains)==4 and q<=F(1,8)
    zero = (0,)*4
    mechanisms = {
        "all_or_none": {zero:1-q,(1,)*4:q},
        "at_most_one": {w: (1-4*q if not any(w) else q) for w in words if sum(w)<=1},
        "independent": {w:q**sum(w)*(1-q)**(4-sum(w)) for w in words}
    }
    compared = {}
    for name, errors in mechanisms.items():
        assert all(sum(p*w[j] for w,p in errors.items())==q for j in range(4))

        def received(bits):
            for flips, probability in errors.items():
                yield tuple(b^d for b,d in zip(bits,flips)), probability

        buckets = posterior_weights(words,received)
        assert all(sum(buckets[w])==F(1,16) for w in words)
        metrics = evaluate(buckets,rays,frame)
        p_odd = sum(p for w,p in errors.items() if sum(w)%2)
        assert F(metrics["Bell_fidelity"])==1-p_odd
        compared[name] = {**metrics,"odd_error":str(p_odd)}
    assert compared["all_or_none"]["Bell_fidelity"]=="1"
    assert F(compared["at_most_one"]["Bell_fidelity"])==1-4*q
    return {"original_birth_window_and_tree_branches_checked":1308,
            "physical_trine_rebuilt":True, "individual_channel_TVs":list(map(str,tv)),
            "four_different_independent_notices":distinct,
            "identical_one_link_calibrations_and_all_received_word_laws":compared}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=json.dumps(calculate(json.loads((HERE/"inputs.json").read_bytes())),indent=2)+"\n"
    target=HERE/"results.json"
    if args.check:
        if target.read_text(encoding="utf-8")!=result:
            raise SystemExit("2000 feedback transfer changed")
    else:
        target.write_text(result,encoding="utf-8")
    print("2000",hashlib.sha256(result.encode()).hexdigest()[:12])
