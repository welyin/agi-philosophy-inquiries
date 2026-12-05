"""Diagonalize the actual color-invariant exchange actuator before assigning energy or heat."""
import argparse
from hashlib import sha256
import json
from math import exp, hypot, log, tanh
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
X = np.array([[0.,1.],[1.,0.]])
Z = np.diag([1.,-1.])
I = np.eye(2)


def sector(x, strength, coupling, gap, temperature):
    h = strength*x*I+gap*(I-Z)/2+coupling*x*X
    vals, vectors = np.linalg.eigh(h)
    rates = np.exp(-(vals-vals[0])/temperature)
    probs = rates/rates.sum()
    ground = vectors[:,0]
    if ground[0] < 0:
        ground = -ground
    splitting = hypot(gap,2*coupling*x)
    refprob = (1-gap/splitting)/2
    assert np.isclose(abs(ground[1])**2,refprob)
    assert np.isclose(vals[0],strength*x-gap*refprob/(1-2*refprob))
    assert np.isclose(np.diff(vals)[0],splitting)
    entropy = -sum(p*log(p) for p in probs)
    free = vals[0]-temperature*log(rates.sum())
    energy = float(probs@vals)
    assert np.isclose(energy-free,temperature*entropy)
    assert np.isclose(energy,strength*x+gap/2-splitting*tanh(splitting/(2*temperature))/2)
    return {"x":x,"ground":float(vals[0]),"gap":splitting,
            "excitation_of_bare_actuator_in_ground":refprob,
            "bare_actuator_energy_in_ground":gap*refprob,
            "interaction_energy_in_ground":float(coupling*x*(ground@X@ground)),
            "ground_vector":ground,"free":free,"energy":energy,"entropy":entropy}


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    prior = json.loads((HERE/cfg["source_evidence"]).read_bytes())
    d,k,t = (cfg[name] for name in ("bare_control_gap","coupling_times_normalized_casimir",
                                     "temperature_in_energy_units"))
    fundamental = cfg["measured_ground_energy_fundamental_above_vacuum"]
    strength = fundamental+(hypot(d,2*k)-d)/2
    assert strength >= abs(k)
    sample = lambda x: sector(x,strength,k,d,t)
    parent = sample(4)
    blank = sample(0)
    first = sample(1)
    children = []
    for case in prior["outcomes"]:
        num, _, den = case["quadratic_energy"].partition("/")
        child = sample(int(num)/int(den or 1))
        weight = case["dimension"]/45
        data = {key:child[key] for key in ("x","ground","gap","excitation_of_bare_actuator_in_ground",
                                            "bare_actuator_energy_in_ground","interaction_energy_in_ground")}
        data.update(label=case["label"],weight=weight,
                    matched_ground_partner_return=float((child["ground_vector"]@parent["ground_vector"])**2),
                    isothermal_work=child["free"]-parent["free"],
                    reversible_heat=t*(child["entropy"]-parent["entropy"]),
                    internal_energy_change=child["energy"]-parent["energy"])
        assert np.isclose(data["internal_energy_change"],data["isothermal_work"]+data["reversible_heat"])
        children.append(data)
    mean = lambda key:sum(child["weight"]*child[key] for child in children)
    observed_at_one = first["excitation_of_bare_actuator_in_ground"]
    reconstructed_k2 = d*d*((1-2*observed_at_one)**(-2)-1)/4
    assert np.isclose(reconstructed_k2,k*k)
    static = {"vacuum_gap":blank["gap"],"fundamental_ground_energy":first["ground"],
              "fundamental_control_excitation":observed_at_one,
              "abs_coupling_from_independent_control":reconstructed_k2**0.5,
              "strength_from_fundamental_and_control":strength}
    avg = {"post_fusion_ground_energy":mean("ground"),"old_ground_energy":parent["ground"],
           "mean_ground_increment":mean("ground")-parent["ground"],
           "ground_increment_defect_from_one":mean("ground")-parent["ground"]-first["ground"],
           "isothermal_work":mean("isothermal_work"),"reversible_heat":mean("reversible_heat"),
           "internal_energy_change":mean("internal_energy_change")}
    # A sudden contact keeps the original actuator state. Its mean can be evaluated
    # directly before relaxation, independently of any Gibbs bath or work protocol.
    old = parent["ground_vector"]
    sudden_increment = (strength+k*(old@X@old))*(mean("x")-parent["x"])
    after_sudden = sum(c["weight"]*float(old@(strength*c["x"]*I+d*(I-Z)/2+k*c["x"]*X)@old)
                       for c in children)
    assert np.isclose(after_sudden-parent["ground"],sudden_increment)
    assert after_sudden >= mean("ground")-1e-12 and abs(mean("x")-5)<1e-12
    avg.update(sudden_increment_old_control=sudden_increment,
               excess_sudden_over_adiabatic=after_sudden-mean("ground"))
    def rounded(value):
        if isinstance(value,dict):
            return {k:rounded(v) for k,v in value.items()}
        if isinstance(value,list):
            return [rounded(v) for v in value]
        return round(float(value),10) if isinstance(value,(float,np.floating)) else value
    return rounded({"round":2344,"calibration":static,"held_out_branches":children,
                    "means_same_old_sector":avg,"new_observations":0})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    raw = (json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    path = HERE/"results.json"
    if args.check:
        assert path.read_bytes() == raw
    else:
        with path.open("xb") as out:
            out.write(raw)
    print("2344",sha256(raw).hexdigest()[:12])
