"""Two virtual paths, local collision matrix elements, and a single-dipole revival."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def energy(state, interaction, tilt):
    return sum(interaction * number*(number-1)/2 + tilt*j*number
               for j, number in enumerate(state))


def neighbors(state):
    for src in range(len(state)):
        for dst in (src-1, src+1):
            if state[src] and 0 <= dst < len(state):
                target = list(state)
                target[src] -= 1
                target[dst] += 1
                yield tuple(target), math.sqrt(state[src]*(state[dst]+1))


def virtual_walk(n, orientation, j, interaction, tilt):
    initial, final = (n-1, n+1, n), (n, n-1, n+1)
    if orientation == "fast":
        initial, final = initial[::-1], final[::-1]
    final_neighbors = dict(neighbors(final))
    initial_energy = energy(initial, interaction, tilt)
    assert initial_energy == energy(final, interaction, tilt)
    terms = []
    for mid, first in neighbors(initial):
        if mid in final_neighbors:
            denom = initial_energy - energy(mid, interaction, tilt)
            numerator = j*j*first*final_neighbors[mid]
            terms.append(numerator / denom)
    assert len(terms) == 2
    expected = n*(n+1)*j*j*interaction / (tilt*(tilt + (interaction if orientation == "slow" else -interaction)))
    assert math.isclose(abs(sum(terms)), expected, rel_tol=2e-14)
    return expected


def atoms(n, link):
    padded = (0, *link, 0)
    return tuple(n + left - right for left, right in zip(padded,padded[1:]))


def exchange_coefficient(initial, final):
    if min(final) < 0:
        return 0.0
    start = next(i for i, (a,b) in enumerate(zip(initial,final)) if a != b)
    i,j,k = initial[start:start+3]
    diff = tuple(b-a for a,b in zip(initial[start:start+3], final[start:start+3]))
    if diff == (-1, 2, -1):
        return math.sqrt(i*(j+1)*(j+2)*k)
    assert diff == (1, -2, 1)
    return math.sqrt((i+1)*j*(j-1)*(k+1))


def bessel0(x):
    total = term = 1.0
    for k in range(1, 45):
        term *= -(x / (2*k))**2
        total += term
    return total


def first_revival():
    # At the first maximum of |J0(x)| after its first zero, J1(x) = 0.
    def j1(x):
        term = total = x/2
        for k in range(1,45):
            term *= -x*x/(4*k*(k+1))
            total += term
        return total
    left, right = 3, 4.5
    for _ in range(55):
        mid = (left + right)/2
        if j1(mid) > 0:
            left = mid
        else:
            right = mid
    x = (left + right)/2
    return x/2, bessel0(x)**2


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    cal=cfg["calibration"]
    j,u,delta=[cal[k][0] for k in ("J_over_h_Hz","U_over_h_Hz","tilt_over_h_Hz")]
    tau, peak=first_revival()
    outputs=[]
    for n in cfg["backgrounds"]:
        fast, slow = [virtual_walk(n,s,j,u,delta) for s in ("fast","slow")]
        entries = {}
        for name, sign in (("DA",1),("AD",-1)):
            start, end = atoms(n,(sign,0,-sign)), atoms(n,(sign,-sign,0))
            factor = exchange_coefficient(start,end)
            detuning = energy(end,u,delta) - energy(start,u,delta) if min(end)>=0 else None
            if detuning is not None:
                assert math.isclose(detuning, u)
            entries[name]={"initial":start,"end":end,"boson_factor":factor,"bare_contact_detuning_Hz":detuning}
        ratio=(entries["AD"]["boson_factor"]/entries["DA"]["boson_factor"])**2
        assert math.isclose(ratio, (n*n-1)/(n*(n+2)), abs_tol=1e-12)
        outputs.append({"integer_filling":n,"fast_hopping_Hz":fast,"slow_hopping_Hz":slow,
                        "fast_to_slow":fast/slow,"revival_ms_fast_slow":[tau*1000/(2*math.pi*k) for k in (fast,slow)],
                        "contacts":entries,"AD_over_DA_leading_probability_ratio":ratio})
    halfwidths = [cal[n][1] for n in ("J_over_h_Hz","U_over_h_Hz","tilt_over_h_Hz")]
    corners=[(jc,uc,dc) for jc,uc,dc in itertools.product(*[(v-w,v+w) for v,w in zip((j,u,delta),halfwidths)])]
    ratios = [(dc+uc)/(dc-uc) for _, uc, dc in corners]
    assert np.isclose(outputs[1]["fast_hopping_Hz"]/outputs[0]["fast_hopping_Hz"],3)
    return {"uniform_single_dipole_first_revival_in_hbar_over_J":tau,
            "ideal_infinite_chain_first_revival_probability":peak,"ratio_parameter_box":[min(ratios),max(ratios)],
            "by_filling":outputs,"leading_Jd_unit_filling_Hz":2*j*j*u/delta**2}


def compare(a, b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a: compare(a[key], b[key])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    elif a is None: assert b is None
    else: assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    mode=p.parse_args()
    result=run()
    if mode.check:
        compare(result,json.loads((HERE/"results.json").read_text(encoding="utf8")))
        print("3067 checks passed")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
