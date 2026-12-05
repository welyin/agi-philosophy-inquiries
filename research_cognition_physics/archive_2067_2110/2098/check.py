"""Clock-gated coastal occupation of the same finite source; exact tagged flows."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, HERE / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def minimum_reads(cfg, radius):
    return math.ceil(math.log(4/cfg["joint_sampling_error_probability"])/(2*radius**2))

def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    flux = load("../2095/exact_flux.py", "coast_flux")
    scatter = load("../2092/check.py","coast_scatter")
    bits_order = list(product(range(2),repeat=2))
    states = [(s,tags) for s in bits_order for tags in product(range(3),repeat=4)
              if all(tags.count(i+1)+s[i]==1 for i in (0,1))]
    assert len(states)==21
    joint = Counter()
    for owner in range(4):
        ends = Counter()
        for s,tags in states:
            for side in (1,-1):
                for (tag,end_bits),p in flux.collision((tags[owner],s),side).items():
                    t = list(tags)
                    t[owner] = tag
                    ends[end_bits,tuple(t)] += p/42
                    joint[end_bits,tag] += p/168
        assert set(ends)==set(states) and set(ends.values())=={F(1,21)}
    rows = [list(map(float,scatter.pointer(scatter.probe(1.7,s,1,2.5,2)))) for s in bits_order]
    evt = [sum(joint[s,t] for t in range(3)) for s in bits_order]
    assert evt == [F(x,21) for x in (12,4,4,1)]
    arms = {}
    for name, times in cfg["surveyed_lengths_in_units_of_short_line"].items():
        weights = [sum(joint[s,t]*times[t] for t in range(3)) for s in bits_order]
        mean = sum(weights)
        probs = [p/mean for p in weights]
        corrected = [p / (w/e) for p,w,e in zip(probs,weights,evt)]
        assert [p/sum(corrected) for p in corrected] == evt
        readings = [sum(float(p)*r[j] for p,r in zip(probs,rows)) for j in range(3)]
        arms[name] = dict(prob=[str(p) for p in probs], mean=str(mean),
                          acceptance=str(mean/max(times)), read=[round(x,10) for x in readings])
    assert arms["A_long"]["prob"] == [str(F(x,29)) for x in (18,6,4,1)]
    assert arms["B_long"]["prob"] == [str(F(x,29)) for x in (18,4,6,1)]
    diff = arms["B_long"]["read"][1]-arms["A_long"]["read"][1]
    old = json.loads((HERE/"../2095/results.json").read_bytes())
    spec = json.loads((HERE/"../2092/results.json").read_bytes())
    mix = F(89,250)**7
    assert old["collisions"]==112 and old["block_TV_contraction_up"]==float(F(89,250))
    accept = F(29,63)
    eta = cfg["fractional_window_calibration_budget"]
    bias = float(2*mix/(accept-mix)) + eta/(1-eta) + spec["per_setting_spectral_systematic_bound"]
    shots = cfg["accepted_independent_snapshots_per_arm"]
    radius = math.sqrt(math.log(4/cfg["joint_sampling_error_probability"])/(2*shots))
    assert shots>=minimum_reads(cfg,radius*(1+1e-12)) and diff > 2*(bias+radius)
    return dict(event_prob=[str(x) for x in evt], arms=arms, Xplus_B_minus_A=round(diff,9),
                max_systematic_per_arm=round(bias,9), sampling_radius_per_arm=round(radius,9),
                surviving_difference=round(diff-2*(bias+radius),9), common_group_speed=round(math.sqrt(39)/4,10))

if __name__ == "__main__":
    dest = HERE/"results.json"
    report = run()
    if "--check" in sys.argv:
        assert report==json.loads(dest.read_bytes())
    else:
        with dest.open("x", encoding="utf8") as out:
            json.dump(report,out,indent=2)
            out.write("\n")
    print("2098 marked return-line sampling",hashlib.sha256(dest.read_bytes()).hexdigest()[:12])
