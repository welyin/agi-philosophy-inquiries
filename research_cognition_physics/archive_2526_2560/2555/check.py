"""A phase-boundary calorimeter: geometry, reversible packet swaps, and finite equilibrium."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def face_counts(side):
    cells = side*side
    states = np.arange(1 << cells, dtype=np.int64)
    spins = ((states[:, None] >> np.arange(cells)) & 1).reshape(-1, side, side)
    dx = np.sum(spins != np.roll(spins, 1, axis=2), axis=(1, 2))
    dy = np.sum(spins != np.roll(spins, 1, axis=1), axis=(1, 2))
    return states, dx, dy


def statistics(hist, b, cells):
    ell = np.arange(len(hist))
    weights = hist*np.exp(-b*ell)
    prob = weights/weights.sum()
    mean = np.dot(prob, ell)
    variance = np.dot(prob, (ell-mean)**2)
    return {"mean_area":round(cells+mean, 9),
            "entropy_over_kB":round(math.log(weights.sum())+b*mean, 9),
            "heat_capacity_over_kB":round(b*b*variance, 9)}, prob


def packet_match(size, before, delta):
    """Largest rank-matched involution between input and output energy sectors."""
    levels = [[j for j in range(1 << size) if j.bit_count() == k] for k in range(size+1)]
    old_level = before.bit_count()
    new_level = old_level-delta
    if not 0 <= new_level <= size:
        return None
    rank = levels[old_level].index(before)
    return levels[new_level][rank] if rank < len(levels[new_level]) else None


def test_contacts(states, ell, cells, b, size):
    r = 1/(1+math.exp(2*b))
    probs = [r**j.bit_count()*(1-r)**(size-j.bit_count()) for j in range(1 << size)]
    acc = {}
    for delta in range(-2, 3):
        allowed = [j for j in range(1 << size) if packet_match(size,j,delta) is not None]
        acc[delta] = sum(probs[j] for j in allowed)
        for j in allowed:
            out = packet_match(size,j,delta)
            assert packet_match(size,out,-delta) == j and j.bit_count()-out.bit_count() == delta
    stationary = np.exp(-b*ell)
    for i in range(cells):
        other = states ^ (1 << i)
        delta = ell[other]-ell
        assert np.all(delta % 2 == 0)
        direct = np.array([acc[int(n)//2] for n in delta])
        assert np.allclose(stationary*direct, stationary[other]*direct[other])
    visited, queue = {0}, [0]
    while queue:
        old = queue.pop()
        for i in range(cells):
            other = old ^ (1 << i)
            if other not in visited and acc[int(ell[other]-ell[old])//2] > 0:
                visited.add(other)
                queue.append(other)
    return {"packet_bits":size,"flat_escape_probability":round(acc[2], 10),
            "reachable_label_states":len(visited)}


def solve():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    rows=[]
    for side in cfg["side_lengths"]:
        states, dx, dy = face_counts(side)
        ell = dx+dy
        hist = np.bincount(ell)
        cells=side*side
        assert hist[0] == 2 and np.flatnonzero(hist)[1] == 4
        data={"side":side, "states":len(states),
              "first_shells":[[int(k),int(hist[k])] for k in np.flatnonzero(hist)[:5]],
              "equilibrium":{}}
        b1,b2=cfg["beta_epsilon"]
        s1,p1=statistics(hist,b1,cells)
        s2,p2=statistics(hist,b2,cells)
        data["equilibrium"]={str(b1):s1,str(b2):s2}
        predicted=p1*np.exp(-(b2-b1)*np.arange(len(hist)))
        assert np.max(abs(p2-predicted/predicted.sum())) < 1e-14
        first = np.flatnonzero(hist)[:3]
        def micro_slope(i,j):
            return (math.log(hist[j])-math.log(hist[i]))/(j-i)
        data["first_two_entropy_slopes"]=[round(micro_slope(*first[:2]),8),
                                           round(micro_slope(*first[1:]),8)]
        # Axis-only increments are actually available, so the calorimeter can test anisotropy.
        flips=states ^ 1
        pairs = set(zip(dx[flips]-dx, dy[flips]-dy))
        assert {(2,0),(0,2)} <= pairs
        if side==3:
            data["contacts"]=[test_contacts(states,ell,cells,b1,size)
                              for size in cfg["energy_packet_sizes"]]
            assert [v["reachable_label_states"] for v in data["contacts"]] == [1,len(states)]
        rows.append(data)
    r=1/(1+math.exp(2*cfg["beta_epsilon"][0]))
    old=json.loads((HERE.parent/"../archive_2486_2525/2495/results.json").read_text(encoding="utf-8"))
    eligibility={}
    for key, freq in old["all_starts"]["tables_in_00_01_10_11_order"].items():
        even=(freq[0]+freq[3])/sum(freq)
        eligibility[key]=round(even*r*r, 10)
    return {"lattices":rows,"new_area_four_face_probability_per_all_starts":eligibility,
            "energy_gain_epsilon_per_accepted_nucleation":4}


if __name__ == "__main__":
    command=argparse.ArgumentParser()
    command.add_argument("--check",action="store_true")
    raw=(json.dumps(solve(),indent=2)+"\n").encode()
    target=HERE/"results.json"
    if command.parse_args().check:
        assert raw==target.read_bytes()
        print("2555 main",hashlib.sha256(raw).hexdigest()[:12])
    else:
        target.write_bytes(raw)
