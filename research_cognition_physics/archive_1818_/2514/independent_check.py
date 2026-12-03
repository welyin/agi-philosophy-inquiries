"""Signed two-polarity cleanout after a common prompt silicon event."""

import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path


DEST = Path(__file__).with_name("independent_results.json")


def release_charge(kind, position, sign):
    # Positive early bias sends e to weight 1 and h to weight 0.
    coefficient = 1 if kind == "electron" else -1
    end = int(coefficient == sign)
    return coefficient*(end-position)


def event(name, electron_ends, hole_ends, recoil, stored):
    half = F(1,2)
    prompt = sum(x-half for x in electron_ends) + sum(half-x for x in hole_ends)
    remaining = ([("electron",x) for x in electron_ends if x != 1] +
                 [("hole",x) for x in hole_ends if x != 0])
    charge = {sgn:sum(release_charge(q,x,sgn) for q,x in remaining) for sgn in (-1,1)}
    assert charge[1]-charge[-1] == len(remaining)
    return {"name":name, "prompt_induced_e":float(prompt),
            "prompt_zero_bias_energy_eV_given_same_stored_energy":float(recoil-stored),
            "prompt_100V_energy_eV":float(recoil-stored+100*prompt),
            "remaining_individual_carriers":len(remaining),
            "release_induced_e_forward":float(charge[1]),
            "release_induced_e_reverse":float(charge[-1]),
            "forward_10V_drift_work_eV":float(10*charge[1]),
            "reverse_10V_drift_work_eV":float(-10*charge[-1])}


def calculate():
    for denominator in range(2,32):
        for numerator in range(denominator+1):
            x=F(numerator,denominator)
            for kind in ("electron","hole"):
                assert release_charge(kind,x,1)-release_charge(kind,x,-1) == 1
    samples=[event("one_pair_reaches_electrodes", [1,F(1,2)], [0,F(1,2)],220,4),
             event("two_pairs_trapped_in_bulk",[F(3,4)]*2,[F(1,4)]*2,220,4)]
    for key in ("prompt_induced_e","prompt_zero_bias_energy_eV_given_same_stored_energy",
                "prompt_100V_energy_eV","release_induced_e_forward"):
        assert samples[0][key]==samples[1][key]
    assert [row["remaining_individual_carriers"] for row in samples]==[2,4]
    eta, error = F(1,10), F(1,10)
    bands=[[float((1-eta)*n-error),float(n+error)] for n in (2,4)]
    assert bands[0][1] < bands[1][0]
    return {"round":2514, "examples_are_synthetic":True,
            "prompt_fields_V_per_cm":[0,100/0.4],
            "conditional_examples":samples,
            "separation_at_release_10V_eV":20,
            "proposed_release_inefficiency":float(eta),
            "proposed_sum_of_charge_meter_errors_in_e":float(error),
            "bands_for_two_and_four_remaining":bands,
            "conditions":"Identical preparation; complete endpoints, or specified efficiency; "
                         "no injected or multiplied carriers; both branches include zero response."}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    blob=(json.dumps(calculate(),indent=2,sort_keys=True)+"\n").encode()
    if opts.check:
        if json.loads(DEST.read_bytes())!=json.loads(blob):
            raise SystemExit("2514 independent mismatch")
    else:
        DEST.write_bytes(blob)
    print("2514 independent",hashlib.sha256(blob).hexdigest()[:12])
