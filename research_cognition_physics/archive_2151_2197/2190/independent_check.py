"""Participant-dependent split costs can bypass the dark direction of a rank-two bare link."""
import argparse
import itertools
import json
from math import pi
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
STATES=list(itertools.combinations(range(6),3))
LEFT, RIGHT=STATES.index((0,1,2)),STATES.index((3,4,5))
SPLIT=[k for k in range(20) if k not in (LEFT,RIGHT)]
T=np.array([[1.,1.,0.],[1.,1.,0.],[0.,0.,1.]])


def hop_matrix():
    move=np.zeros((20,20))
    for j, state in enumerate(STATES):
        for source in range(3):
            if source not in state:
                continue
            others=list(state)
            sign=(-1)**others.index(source)
            others.remove(source)
            for target in range(3,6):
                if target in others:
                    continue
                dest=STATES.index(tuple(sorted([*others,target])))
                move[dest,j]=sign*(-1)**sum(i<target for i in others)*T[target-3,source]
    return move+move.T


def split_cost(tag):
    e=np.ones(20)
    e[[LEFT,RIGHT]]=0
    for sites in [tag, tuple(sorted((i+3)%6 for i in tag))]:
        e[STATES.index(sites)]+=0.5
    return e


def cubic(hop, e):
    inv=np.zeros(20)
    inv[SPLIT]=1/e[SPLIT]
    return ((hop[RIGHT,:]*inv) @ hop @ (inv*hop[:,LEFT]))


def trial(hop, e, strength, end_time):
    energies, vec=np.linalg.eigh(np.diag(e)+strength*hop)
    amps=vec@(np.exp(-1j*energies*end_time)*vec[LEFT,:])
    return float(abs(amps[RIGHT])**2),float(sum(abs(amps[SPLIT])**2))


def run():
    assert np.linalg.matrix_rank(T)==2
    hop=hop_matrix()
    inert=split_cost((1,2,5))
    active=split_cost((1,2,3))
    assert np.array_equal(np.sort(inert),np.sort(active))
    a,b=cubic(hop,inert),cubic(hop,active)
    assert abs(a)<1e-12 and abs(abs(b)-4/3)<1e-12
    rows={}
    for ratio in (10,20,30,40,60):
        t=1/ratio
        end=pi/(2*abs(b)*t**3)
        pa,unused=trial(hop,inert,t,end)
        pb,leak=trial(hop,active,t,end)
        assert pa<1e-18
        rows[str(ratio)]={"time_in_inverse_barrier_units":round(end,6),
                          "inert_full_transfer":round(pa,10),
                          "swapped_cost_full_transfer":round(pb,10),
                          "swapped_cost_split_at_readout":round(leak,10)}
    return {"three_body_split_hist_both":{"ordinary":16,"cost_three_halves":2},
            "rank_one_particle_hopping":2,"third_order_inert":round(a,10),
            "third_order_swapped_cost":round(b,10),"barrier_over_hopping":rows}


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=run()
    if args.check:
        assert json.loads((HERE/"independent_results.json").read_bytes())==result
        print("Matched split spectra and identical one-particle hopping, distinct three-body transfer verified")
    else:
        print(json.dumps(result,indent=2))
