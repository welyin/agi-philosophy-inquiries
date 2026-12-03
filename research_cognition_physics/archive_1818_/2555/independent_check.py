"""Fully enumerated movies of one active Ising surface pixel and its finite heat tokens."""
import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path


RESULT = Path(__file__).with_name("independent_results.json")
P_HOT, P_COLD = F(1,3), F(1,9)
P = (P_HOT+P_COLD)/2


def bernoulli(x, p):
    return p if x else 1-p


def entropy(p):
    return -float(p)*math.log(float(p))-float(1-p)*math.log(float(1-p))


def enumerate_paths(n, shown):
    probabilities = {"H":shown/2,"C":shown/2,"?":1-shown}
    populations = {"H":P_HOT,"C":P_COLD,"?":P}
    symbols = [lab for lab in probabilities if probabilities[lab]]
    mass = F(0)
    kl = 0.0
    tagged_hot_receipt=F(0)
    for x in itertools.product((0,1),repeat=n+1):
        expected = math.prod(bernoulli(i,P) for i in x)
        coarse = F(0)
        for labels in itertools.product(symbols,repeat=n):
            forward = bernoulli(x[0],P)
            reverse = bernoulli(x[-1],P)
            for t,label in enumerate(labels):
                forward *= probabilities[label]*bernoulli(x[t+1],populations[label])
                reverse *= probabilities[label]*bernoulli(x[t],populations[label])
            coarse += forward
            kl += float(forward)*math.log(float(forward/reverse))
            tagged_hot_receipt += forward*sum(
                (x[i+1]-x[i]) for i,label in enumerate(labels) if label=="H")
        assert coarse==expected
        mass += coarse
    assert mass == 1
    assert tagged_hot_receipt == n*shown*F(1,18)
    return kl


def calculate():
    n=3
    sigma=math.log(4)/18
    rows=[]
    for shown in (F(0),F(1,4),F(1,2),F(1)):
        kl=enumerate_paths(n,shown)
        assert abs(kl/n - float(shown)*sigma) < 1e-13
        rows.append({"source_label_read_probability":float(shown),
                     "observed_forward_reverse_KL_per_tick":round(kl/n,11)})
    return {"allowed_energy_gap_in_J_units":8,"area_change_in_face_units":4,
            "stationary_hot_cold_and_single_probabilities":[float(P_HOT),float(P_COLD),float(P)],
            "hot_reservoir_mean_supply_in_units_of_gap_per_tick":round(1/18,11),
            "total_heat_per_tick_in_stationary_mean":0,
            "two_source_thermostats_entropy_in_kB":round(sigma,11),
            "sorted_single_return_token_entropy_increase_nats_per_tick":
            round(entropy(P)-(entropy(P_HOT)+entropy(P_COLD))/2,11),
            "enumerated_ticks":n,"label_erasure_rows":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.dumps(calculate(),sort_keys=True,indent=2,ensure_ascii=False)+"\n"
    if args.check:
        if RESULT.read_text(encoding="utf-8") != data:
            raise SystemExit("stored results differ")
    else:
        RESULT.write_bytes(data.encode("utf-8"))
    print(hashlib.sha256(data.encode("utf-8")).hexdigest()[:12])
