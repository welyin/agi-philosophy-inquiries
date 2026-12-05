"""Concentrate a finite batch of the parity-phase material without reading its common sign."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def pair_intervals(weights):
    """Half-turn pairing of integer intervals. Entries give unnormalized weights per endpoint."""
    total = sum(weights)
    # Double the circle so that its half circumference is always integer.
    ends = np.cumsum([0]+[2*w for w in weights])
    cuts = sorted({0, total} | {int(b % total) for b in ends})
    pieces = []
    for start, stop in zip(cuts, cuts[1:]):
        i = int(np.searchsorted(ends, start, side="right")-1)
        j = int(np.searchsorted(ends, start+total, side="right")-1)
        assert i != j
        pieces.append((i,j,(stop-start)/2))
    return pieces


def pointer_check(words, effects, m):
    """Binary conditional pointer measurements, with angles compiled from parity selectors."""
    count = 1 << m
    sig = np.array([[1-2*((x & mask).bit_count()%2) for mask in range(count)]
                    for x in range(count)])
    outcomes, dim = effects.shape
    rebuilt = np.zeros_like(effects)
    max_depth = 0

    def node(lo, hi, path_probs, depth):
        nonlocal max_depth
        if hi-lo==1:
            rebuilt[lo] = path_probs
            max_depth = max(max_depth, depth)
            return
        mid = (lo+hi)//2
        total = effects[lo:hi].sum(axis=0)
        left = effects[lo:mid].sum(axis=0)
        p = np.ones(dim)
        np.divide(left, total, out=p, where=total>0)
        desired = np.zeros(count)
        desired[words] = np.arccos(np.sqrt(np.clip(p,0,1)))
        coeff = sig.T @ desired / count
        # theta(x)=sum(c) - 2 sum c_i parity(i&x). Only positive times required.
        actual = np.full(count, sum(coeff)%(2*math.pi))
        for mask in range(1,count):
            actual += ((-2*coeff[mask])%(2*math.pi))*(1-sig[:,mask])/2
        assert np.max(abs(np.exp(1j*actual)-np.exp(1j*desired)))<2e-12
        node(lo, mid, path_probs*np.cos(actual[words])**2, depth+1)
        node(mid, hi, path_probs*np.sin(actual[words])**2, depth+1)

    node(0, outcomes, np.ones(dim), 0)
    np.testing.assert_allclose(rebuilt,effects,atol=2e-12)
    return max_depth


def test_sector(words, m):
    w = [3**x.bit_count() for x in words]
    total = sum(w)
    heavy = int(np.argmax(w))
    largest = w[heavy]/total
    if largest<=.5:
        edges = pair_intervals(w)
        failure = np.zeros(len(w))
    else:
        edges = [(i,heavy,float(a)) for i,a in enumerate(w) if i!=heavy]
        failure = np.zeros(len(w))
        failure[heavy] = (2*w[heavy]-total)/w[heavy]
    effects = []
    for i,j,t in edges:
        e = np.zeros(len(w))
        e[i],e[j] = t/w[i],t/w[j]
        amps = np.sqrt(e*np.array(w)/total)
        assert math.isclose(amps[i],amps[j]) and np.count_nonzero(amps)==2
        effects.append(e)
    if failure[heavy]>0:
        effects.append(failure)
    effects=np.array(effects)
    np.testing.assert_allclose(effects.sum(axis=0),1)
    depth=pointer_check(words,effects,m)
    prob=2*sum(t for _,_,t in edges)/total
    dominant=max(.5,largest)
    return dict(parity_probability=total/(4**m),largest_conditional=largest,
                possible_bell=prob, best_fidelity=.5+math.sqrt(dominant*(1-dominant)),
                instrument_leaves=len(effects), binary_depth=depth)


def calculate():
    table={}
    theta=math.pi/3
    for m in range(1,6):
        word_groups=[[x for x in range(1<<m) if x.bit_count()%2==p] for p in (0,1)]
        sectors=[test_sector(words,m) for words in word_groups]
        for p, words in enumerate(word_groups):
            for sign in (-1,1):
                reference=np.exp(-1j*sign*m*theta)*(1j*sign)**p
                for x in words:
                    k=x.bit_count()
                    amp=(np.exp(-1j*sign*theta)*math.cos(theta))**(m-k)
                    amp*=(np.exp(-1j*sign*theta)*(1j*sign)*math.sin(theta))**k
                    real_sign=(-1)**(k*(k-1)//2)
                    assert abs(amp*real_sign/reference-math.sqrt(3**k/(4**m)))<1e-13
        success=sum(s["parity_probability"]*s["possible_bell"] for s in sectors)
        fidelity=sum(s["parity_probability"]*s["best_fidelity"] for s in sectors)
        table[str(m)]=dict(sectors=sectors, exact_success=success, half_diamond=1-fidelity)
    np.testing.assert_allclose([x["exact_success"] for x in table.values()],
                               [0,.5,23/32,115/128,1],atol=1e-12)
    assert abs(table["2"]["half_diamond"]-1/8)<1e-13
    # Gauge phase: an independently supplied purification with stable sign, before
    # any extra correction of the material phase. Spectator does not undergo gates.
    g = {}
    for p in (0,1):
        phase=np.exp(-2j*5*theta)*((-1)**p)
        g[str(p)] = dict(partner_fidelity=abs(.75+.25*phase)**2,
                         compensating_2gt_over_hbar=np.angle(phase)%(2*math.pi))
    return dict(batch=table, partner_of_named_sign_at_m5=g)


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(y) for y in x]
    return round(float(x),10) or 0.


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    check=p.parse_args().check
    result=rounded(calculate())
    content=(json.dumps(result,indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if check:
        if json.loads(path.read_bytes())!=result:
            raise SystemExit("Independent 1989 result changed")
    else:
        path.write_bytes(content)
    print("1989 independent",hashlib.sha256(content).hexdigest()[:12])
