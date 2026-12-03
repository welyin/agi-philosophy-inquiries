"""Marked return windows after each collision of the same four-packet inventory."""
import argparse
import hashlib
import importlib.util
import json
import math
from collections import Counter
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load_collision():
    path = HERE.parent / "2095" / "exact_flux.py"
    spec = importlib.util.spec_from_file_location("original_four_packet_flux", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.collision


def marked_transition():
    collision = load_collision()
    inventories = [(s, tags) for s in product(range(2), repeat=2)
                   for tags in product(range(3), repeat=4)
                   if all(s[i]+tags.count(i+1) == 1 for i in (0, 1))]
    assert len(inventories) == 21
    states = [(x, owner) for x in inventories for owner in range(4)]
    idx = {y:i for i,y in enumerate(states)}
    K = np.full((84,84), F(0), dtype=object)
    for row, ((bits, tags), old_owner) in enumerate(states):
        for owner in range(4):
            for side in (-1,1):
                for (tag,end),p in collision((tags[owner],bits),side).items():
                    after = list(tags)
                    after[owner] = tag
                    dest = idx[((end,tuple(after)),owner)]
                    K[row,dest] += p/8
    assert all(x == 1 for x in K.sum(axis=0)) and all(x == 1 for x in K.sum(axis=1))
    # A fixed named owner leaves the complete stationary inventory uniform.
    for owner in range(4):
        block = 4*K[::4,owner::4]
        assert np.array_equal(block,block.T) and all(x == 1 for x in block.sum(axis=0))
    return states,K


def expanded_laws(rows, durations, horizon=2):
    """Enumerate each possible return length and actual elapsed time cell."""
    joint = [np.zeros((len(rows),len(rows))) for lag in range(horizon+1)]
    for origin, choices in enumerate(durations):
        for length, weight in choices:
            for age in range(length):
                frontier = {(origin,length,age):float(weight)}
                for lag in range(horizon+1):
                    for (y,_,_),mass in frontier.items():
                        joint[lag][origin,y] += mass
                    if lag == horizon:
                        break
                    following = Counter()
                    for (y,h,a),mass in frontier.items():
                        if a+1 < h:
                            following[(y,h,a+1)] += mass
                        else:
                            for dest,p in rows[y]:
                                for newh,prob in durations[dest]:
                                    following[(dest,newh,0)] += mass*p*float(prob)
                    frontier = following
    normal = joint[0].sum()
    return [m/normal for m in joint]


def run():
    states,K = marked_transition()
    tags = [tags[o] for (bits,tags),o in states]
    source_q = F(tags.count(1),len(tags))
    mean_h = 1+2*source_q
    assert (source_q,mean_h) == (F(4,21),F(29,21))
    hist = []
    for bits in product(range(2),repeat=2):
        counts = Counter(tag for ((s,_),_),tag in zip(states,tags) if s == bits)
        hist.append([str(F(counts[i],sum(counts.values()))) for i in range(3)])
    models = [[([(3,F(1))] if model == 0 else [(1,F(1,2)),(5,F(1,2))])
               if tag == 1 else [(1,F(1))] for tag in tags] for model in range(2)]
    bank = np.asarray(K,dtype=float)
    sparse = [[(j,v) for j,v in enumerate(row) if v] for row in bank]
    js, survival = [], []
    for model in models:
        ls = expanded_laws(sparse,model)
        js.append(ls)
        survival.append([str(sum(p*max(h-lag,0) for choices in model for h,p in choices)
                             /(84*mean_h)) for lag in (1,2)])
    assert survival == [["8/29","4/29"],["8/29","6/29"]]
    assert all(np.allclose(js[0][i],js[1][i],rtol=0,atol=2e-15) for i in (0,1))
    step = np.eye(84)-bank
    D = np.diag([0.5*(t==1) for t in tags])
    delta = step@D@step/(84*float(mean_h))
    assert np.allclose(js[1][2]-js[0][2],delta,rtol=0,atol=2e-15)
    # Use only the measured A occupation at the two times. Exact local projection.
    occ = np.array([F(s[0]) for (s,_),_ in states],dtype=object)
    Kf = K@occ
    fK = occ@K
    shift = sum((occ[i]-fK[i])*(occ[i]-Kf[i]) for i,t in enumerate(tags) if t==1)/(168*mean_h)
    assert shift != 0
    f = np.array(occ,dtype=float)
    local = [float(f@ls[2]@f) for ls in js]
    assert abs(local[1]-local[0]-float(shift)) < 5e-15
    old = json.loads((HERE.parent/"2095"/"results.json").read_bytes())
    mix = F(89,250)**7
    assert old["collisions"] == 112 and mix < F(725,10**6)
    lows = [source_q-mix,source_q+mix]
    intervals = [[round(float(factor*q/(1+2*q)),10) for q in lows]
                 for factor in (1,F(3,2))]
    margin = min(F(5,29) - lows[1]/(1+2*lows[1]), F(3,2)*lows[0]/(1+2*lows[0]) - F(5,29))
    assert margin > 0
    shots = math.ceil(math.log(40)/(2*float(margin)**2))
    return dict(post_event_conditional_tag_0_A_B_by_00_01_10_11=hist,
                marked_states=len(states), p_A_event=str(source_q), mean_return_time=str(mean_h),
                common_acceptance_five_cell_proposal=str(mean_h/5),
                same_flight_at_lags_1_2_deterministic_and_lottery=survival,
                two_tick_joint_A_occupied_fixed_and_lottery=[round(x,12) for x in local],
                lottery_minus_fixed_exact_joint_A_occupied=str(shift),
                lottery_minus_fixed_joint_A_occupied=round(float(shift),12),
                finite_112_same_flight_intervals=intervals,
                sufficient_accepted_independent_shots_per_arm_95_simultaneous=shots,
                ideal_infinite_preparation_sufficient_shots=math.ceil(29**2*math.log(40)/2))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--check",action="store_true")
    path = HERE/"independent_results.json"
    data = (json.dumps(run(),indent=2)+"\n").encode()
    if arg.parse_args().check:
        if data != path.read_bytes():
            raise SystemExit("independent return-window checks differ")
    else:
        path.write_bytes(data)
    print("2098 time-of-return test",hashlib.sha256(data).hexdigest()[:12])

