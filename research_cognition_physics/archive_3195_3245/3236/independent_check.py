"""Exact RK dimer structure factor and oscillator-strength bound on a periodic tube."""
import argparse
from fractions import Fraction as F
from functools import lru_cache
import json
import math
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent


@lru_cache(None)
def layer_matchings(mask):
    if mask == 0:
        return 1
    i = (mask & -mask).bit_length()-1
    # Opposite directed periodic links joining the same two sites are distinct.
    return sum(2*layer_matchings(mask^(1<<i)^(1<<j)) for j in (i^1,i^2) if mask&(1<<j))


def tube(length, c=0.8):
    t = np.array([[layer_matchings(15^(i|j)) if not i&j else 0
                   for j in range(16)] for i in range(16)], dtype=object)
    per = np.linalg.matrix_power(t,length)
    total = int(np.trace(per))
    vertical = F(sum(i.bit_count()*per[i,i] for i in range(16)),4*total)
    sx = (F(1,2)-vertical)/2
    p = F(2*sum(per[i,i] for i in range(16) if (i&3)==3),total)
    q = 2*math.pi/length
    moment = 2*float(p)*math.sin(q/2)**2
    return {"configurations":str(total),"Sx": float(sx),"flippable_xz_fraction":float(p),
            "q":q,"first_moment_per_g":moment,"spectral_mean_per_g":moment/float(sx),
            "fraction_above_threshold_upper":min(1.,moment/(q*c*float(sx))),
            "threshold_in_g":q*c}


def cube_spectrum(c=0.8):
    # Three bits index x, y, z of the eight vertices; each axis has both
    # periodic links. A plaquette is labelled by its origin and ordered plane.
    site_edges = [[] for _ in range(8)]
    for r in range(8):
        for i in range(3):
            e = 3*r+i
            site_edges[r].append(e)
            site_edges[r^(1<<i)].append(e)
    def covers(used, state):
        if used == 255:
            yield state
            return
        r = next(j for j in range(8) if not used & (1<<j))
        for e in site_edges[r]:
            v, axis = divmod(e,3)
            endpoints = (1<<v) | (1<<(v^(1<<axis)))
            if not used & endpoints:
                yield from covers(used|endpoints,state|(1<<e))
    states = list(covers(0,0))
    ids = {s:i for i,s in enumerate(states)}
    h = np.zeros((len(states),)*2)
    op = []
    for k,state in enumerate(states):
        # stagger times exp(-i*pi*z) gives (-1)^(x+y); mean background cancels
        op.append(sum((-1)**((r&3).bit_count()) for r in range(8)
                      if state & (1<<(3*r)))/math.sqrt(8))
        for r in range(8):
            for a,b in [(0,1),(0,2),(1,2)]:
                pair_a = (1<<(3*r+a)) | (1<<(3*(r^(1<<b))+a))
                pair_b = (1<<(3*r+b)) | (1<<(3*(r^(1<<a))+b))
                if (state&pair_a)==pair_a or (state&pair_b)==pair_b:
                    h[k,k] += 1
                    h[k,ids[state^(pair_a|pair_b)]] -= 1
    assert np.allclose(h,h.T) and np.allclose(h.sum(1),0)
    energy, vec = np.linalg.eigh(h)
    weight = abs(vec.T @ op)**2/len(states)
    stats = tube(2,c)
    assert len(states) == int(stats["configurations"])
    assert np.isclose(weight.sum(),stats["Sx"])
    assert np.isclose(weight@energy,stats["first_moment_per_g"])
    bins = {}
    for e in np.unique(np.round(energy,8)):
        v = weight[abs(energy-e)<1e-7].sum()/weight.sum()
        if v>1e-8:
            bins[str(float(max(0.,e)))] = v
    return {"exact_cube_states":len(states),"relative_weights_by_energy_over_g":bins,
            "fraction_above_0p8_pi_g":weight[energy>=c*math.pi].sum()/weight.sum(),
            "moment_bound":stats["fraction_above_threshold_upper"]}


def compute():
    sizes = [2,8,16,32,64,128]
    rows = {str(n):tube(n) for n in sizes}
    q = rows["64"]["q"]
    return {"periodic_tube":rows, "full_cube_diagonalization":cube_spectrum(),
            "transverse_Maxwell_at_same_q_and_v_equal_g":
                {"S":math.sin(q/2), "pole_in_g":2*math.sin(q/2),
                 "fraction_above_0p8_q":int(2*math.sin(q/2)>=.8*q)}}


def rounded(obj):
    if isinstance(obj,dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj,(float,np.floating)):
        return float(f"{obj:.10g}")
    return obj


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    result = rounded(compute())
    dest = HERE/"independent_results.json"
    if p.parse_args().check:
        assert json.loads(dest.read_text(encoding="utf8")) == result
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("3236 independent: exact RK activity and static flux, frequency bounds and 144-state spectral check")
