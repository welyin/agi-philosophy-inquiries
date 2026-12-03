"""Round 2411. Compare passively sorted latch counts with a randomised latch intervention."""
import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def qclose(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-12)


def probability(odds):
    return odds/(1+odds)


def finite_shell(m, total, face4=4, face6=6):
    closed = math.comb(m, total)
    counts = [math.comb(m+face4, total), math.comb(m+face6, total)]
    odds = Fraction(counts[1], counts[0])
    return [m, total, str(odds), float(probability(odds)),
            float(Fraction(total*face4, m+face4)), float(Fraction(total*face6,m+face6)),
            str(Fraction(counts[0], closed)), str(Fraction(counts[1], closed))]


def transient(d):
    # Each proposal has a fixed inverse, acts as identity when its precondition fails.
    m, total = d["enumerated_bath_size"], d["enumerated_total_quanta"]
    active = {4: d["shape4_active_ports"], 6: d["shape6_active_ports"]}
    ports = d["permanent_face_ports"]
    bath_sites = list(range(m))
    states = []
    for shape in (4,6):
        enabled = bath_sites+[m+j for j in active[shape]]
        for filled in itertools.combinations(enabled, total):
            states.append((shape, sum(1 << j for j in filled)))
    row = {state:i for i,state in enumerate(states)}
    edges = [(i,i+1) for i in range(m-1)] + [(m-1,m+j) for j in range(ports)]
    prop_count = len(edges)+2  # physical wait and empty-face shape proposal
    transition = np.zeros((len(states),len(states)))
    for i,(shape,mask) in enumerate(states):
        transition[i,i] += 1/prop_count
        next_shape = 10-shape if mask < 1 << m else shape
        transition[i,row[next_shape,mask]] += 1/prop_count
        for a,b in edges:
            updated = mask
            is_enabled = b < m or (b-m) in active[shape]
            if is_enabled and ((mask >> a) ^ (mask >> b)) & 1:
                updated ^= (1 << a) | (1 << b)
            transition[i,row[shape,updated]] += 1/prop_count
    qclose(transition,transition.T)
    qclose(transition.sum(axis=1),1)
    remaining = {0}
    reached = set()
    while remaining:
        i = remaining.pop()
        reached.add(i)
        remaining |= set(np.flatnonzero(transition[i] > 0))-reached
    assert len(reached) == len(states)
    old = np.array([shape for shape,_ in states])
    before = np.array([[int(s==g and mask < 1<<m) for s,mask in states] for g in (4,6)], dtype=float)
    before /= 2*math.comb(m,total)
    open_limit = probability(Fraction(math.comb(m+6,total),math.comb(m+4,total)))
    rows = []
    for ticks in d["number_of_ticks_in_holdouts"]:
        distributions = before @ np.linalg.matrix_power(transition,ticks)
        four_to_six, six_to_four = distributions[0,old==6].sum(), distributions[1,old==4].sum()
        end_six = distributions[:,old==6].sum()
        qclose(end_six-.5,four_to_six-six_to_four)
        rows.append([ticks,round(float(four_to_six),9),round(float(six_to_four),9),round(float(end_six),9)])
    qclose((old==6).mean(),float(open_limit))
    return {"number_states":len(states),"proposals_per_tick":prop_count,
            "rows_ticks_P46_P64_Pfinal6_all_start":rows}


def solve():
    d = load(HERE/"inputs.json")
    old_geom = load(HERE/d["geometry_round1828"])
    old_heat = load(HERE/d["thermal_latch"])
    assert old_heat["faces"] == [4,6]
    area4 = old_geom["old_total_area"]
    area6 = old_geom["per_label_measured_six_area"]
    for ap,ag in zip(old_geom["old_shape_face_areas"],area6):
        qclose(round(2*(area4-ap)-ag,8),0)
    x = Fraction(d["bath_boltzmann_excitation_weight"])
    rho = Fraction(d["calibrated_closed_shape6_to_shape4_odds"])
    z=1+x
    shift=probability(rho*z*z)-probability(rho)
    real_weights=[Fraction(1),rho,z**4,rho*z**6] # 4closed,6closed,4open,6open
    real=[w/sum(real_weights) for w in real_weights]
    pi4,pi6=real[0]+real[2],real[1]+real[3]
    # Alternative: fixed G forever, with a genuine heat-equilibrated latch at that G.
    fake=[pi4/(1+z**4),pi6/(1+z**6),pi4*z**4/(1+z**4),pi6*z**6/(1+z**6)]
    assert real == fake
    finite=[finite_shell(m,l) for m,l in d["uniform_finite_shells_ML"]]
    m,l=d["uniform_finite_shells_ML"][0]
    q6=d["finite_alternative_extra_shape6_energy_quanta"]
    g6=d["finite_alternative_shape6_bare_multiplicity"]
    alt_closed = Fraction(g6*math.comb(m,l-q6),math.comb(m,l))
    alt_open = Fraction(g6*math.comb(m+6,l-q6),math.comb(m+4,l))
    assert alt_closed == rho and alt_open < 1
    return {"canonical_p6_pinned_closed_open_and_change":list(map(str,[probability(rho),probability(rho*z*z),shift])),
            "shape_odds_ratio_open_over_closed":str(z*z),
            "free_energy_tilt_in_units_of_kBT": round(-2*math.log(float(z)),10),
            "shift_in_mean_geometric_area_each_seam": [round((a-area4)*float(shift),9) for a in area6],
            "equal_bare_floating_table_4c6c4o6o": list(map(str,real)),
            "frozen_shapes_matching_entire_floating_table_4_6":list(map(str,[pi4,pi6])),
            "finite_rows_M_L_odds_p6_E4_E6_open_closed_counts_ratios":finite,
            "alternate_M7_L2_closed_open_odds":list(map(str,[alt_closed,alt_open])),
            "independent_finite_clocked_protocol":transient(d)}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    encoded=(json.dumps(solve(),indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        if path.read_bytes()!=encoded:
            raise SystemExit("results.json differs")
    else:
        with path.open("xb") as f:
            f.write(encoded)
    print("2411 main",hashlib.sha256(encoded).hexdigest()[:12])

