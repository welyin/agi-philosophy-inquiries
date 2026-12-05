"""Reuse four named material packets: exact joint read/write transition matrices at fixed inventory."""
import argparse
import hashlib
import importlib.util
import json
from itertools import product
from math import ceil,log
from pathlib import Path

import numpy as np
from exact_flux import transition,contract_16


HERE=Path(__file__).resolve().parent


def load_scatter(name):
    spec=importlib.util.spec_from_file_location("address_scatter_2092",HERE/name)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    body=load_scatter(cfg["single_packet_calibration"])
    L=cfg["packet_count"]
    gap=cfg["stop_gap"]
    h,d=cfg["contact_exchange"],cfg["spacing"]
    low,high=cfg["low_kinetic"],cfg["tagged_kinetic"]
    assert high-low==gap
    states=[(bits,tags) for bits in product(range(2), repeat=2)
            for tags in product(range(3),repeat=L) if
            [bits[i]+tags.count(i+1) for i in (0,1)]==cfg["charges"]]
    assert len(states)==L*L+L+1
    basis={state:i for i,state in enumerate(states)}
    scatter={}
    P=np.zeros((len(states),len(states)))
    for row,(bits,tags) in enumerate(states):
        for owner,tag in enumerate(tags):
            x=high if tag else low
            total=x+gap*sum(bits)
            if total not in scatter:
                scatter[total]=body.exact(total,h,gap,d)
            modes,S=scatter[total]
            n=len(modes)
            initial=modes.index((tag,bits))
            for side in (0,1):
                weights=abs(S[:,initial+n*side])**2
                for (final_tag,final_bits),p in zip(modes,weights[:n]+weights[n:]):
                    if p<1e-26:
                        continue
                    final_x=total-gap*sum(final_bits)
                    np.testing.assert_allclose(final_x,high if final_tag else low)
                    final_tags=list(tags)
                    final_tags[owner]=final_tag
                    col=basis[(final_bits,tuple(final_tags))]
                    P[row,col]+=p/(2*L)
    np.testing.assert_allclose(P.sum(axis=1),1,atol=3e-14)
    np.testing.assert_allclose(P,P.T,atol=3e-14)
    stationary=np.full(len(states),1/len(states))
    np.testing.assert_allclose(stationary@P,stationary)
    props=np.array([bits for bits,tags in states])
    flags=np.prod(props,axis=1)
    counts=[sum(tuple(x)==s for x in props) for s in body.BITS]
    marg=stationary@props
    p11=stationary@flags
    independent_11=np.prod(marg)
    assert counts==[12,4,4,1]
    # TV contraction holds for any initial distribution, even before asymptotic mixing.
    power=16
    P16=np.linalg.matrix_power(P,power)
    coeff=max(np.sum(abs(a-b))/2 for a in P16 for b in P16)
    assert (gap,low,high,h,d)==(2.5,.75,3.25,1,2)
    rational=transition(states)
    np.testing.assert_allclose(np.asarray(rational,dtype=float),P,atol=2e-14)
    exact_coefficient=contract_16(rational)
    np.testing.assert_allclose(float(exact_coefficient),coeff,atol=2e-14)
    upper=ceil(exact_coefficient*10000)/10000
    repeats=ceil(log(cfg["goal_TV"])/log(upper))
    steps=power*repeats
    pn=np.linalg.matrix_power(P,steps)
    upper_tv=upper**repeats
    np.testing.assert_array_less(np.max(np.sum(abs(pn-stationary),axis=1)/2),upper_tv+1e-11)
    # A second bound independent of tight decimal certification: every row hits the hub in two steps.
    hub=basis[((1,1),tuple([0]*L))]
    min_hub=np.min((P@P)[:,hub])
    assert min_hub>1e-4
    read=np.array([body.pointer(body.probe(cfg["read_band_center"],s,h,gap,d)) for s in body.BITS])
    separate=np.array([np.prod([p if bit else 1-p for bit,p in zip(s,marg)]) for s in body.BITS])
    def clean(q):return float(f"{q:.10g}")
    return {"complete_states":len(states),"stop_counts_00_01_10_11":counts,
            "shared_total_energy":L*low+gap*sum(cfg["charges"]),
            "level_marginals":list(map(clean,marg)),"actual_11":clean(p11),"independent_same_marginals_11":clean(independent_11),
            "second_largest_transition_eigenvalue":clean(np.linalg.eigvalsh(P)[-2]),
            "all_rows_two_step_hub_lower":clean(min_hub),"block_steps":power,
            "block_TV_contraction_up":upper,"collisions":steps,"guaranteed_TV_at_most":clean(upper_tv),
            "true_worst_TV_at_that_time":clean(np.max(np.sum(abs(pn-stationary),axis=1)/2)),
            "next_read_R_X_Y_stationary":list(map(clean,(np.array(counts)/len(states))@read)),
            "next_read_R_X_Y_independent":list(map(clean,separate@read))}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if cli.parse_args().check:
        assert path.read_bytes()==raw
    else:
        path.write_bytes(raw)
    print("2095 finite circulating material",hashlib.sha256(raw).hexdigest()[:12])
