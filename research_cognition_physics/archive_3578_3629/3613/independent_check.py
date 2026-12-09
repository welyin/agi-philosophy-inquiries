"""Third visit, a preserved Bell witness and coherent decoding of the first two records."""
import itertools
import json
import math
from pathlib import Path
import sys
import numpy as np

OUT = Path(__file__).with_name("independent_results.json")
S, R, X, Y, W, A, B, C = range(8)
INDEX = np.arange(256)


def bit(index, slot):
    return (index >> slot) & 1


def flip(state, slot, condition):
    return state[INDEX ^ (np.asarray(condition, dtype=int) << slot)]


def hadamard(state, slot):
    return ((1-2*bit(INDEX,slot))*state + state[INDEX ^ (1 << slot)]) / math.sqrt(2)


def history(shared, u, v, record_third):
    state = np.zeros(256)
    for x, y, w, s in itertools.product((0,1), repeat=4):
        state[(x << X)+(y << Y)+(w << W)+(s << S)+(s << R)] = 0.25
    state = flip(state,S,bit(INDEX,X))
    state = flip(state,A,bit(INDEX,S))
    state = flip(state,S,u)
    state = flip(state,S,bit(INDEX,X)^bit(INDEX,Y))
    state = flip(state,B,bit(INDEX,S))
    change_mask = bit(INDEX,X) if shared else bit(INDEX,Y)^bit(INDEX,W)
    state = flip(state,S,change_mask^v)
    return flip(state,C,bit(INDEX,S)) if record_third else state


def distribution(state, slots):
    idx = sum(bit(INDEX,slot) << k for k,slot in enumerate(slots))
    return np.bincount(idx, weights=abs(state)**2, minlength=1<<len(slots))


def decoded_fidelity(shared, u, v, copy_first):
    state = history(shared,u,v,False)
    if copy_first:
        state = flip(state,C,bit(INDEX,A))
    state = flip(state,S,bit(INDEX,A)^bit(INDEX,B)^v)
    state = hadamard(hadamard(state,A),B)
    state *= 1-2*((bit(INDEX,A)^bit(INDEX,B))*bit(INDEX,S))
    base = INDEX[(bit(INDEX,S)==0)&(bit(INDEX,R)==0)]
    return float(np.sum(abs(state[base]+state[base^(1<<S)^(1<<R)])**2)/2)


def compute():
    n, omega = 31, .2
    edges = np.arange(1,n+1)
    off = omega*np.sqrt(edges*(n+1-edges))/2
    energy, modes = np.linalg.eigh(np.diag(off,1)+np.diag(off,-1))
    visits = {}
    for fraction in (.7,.8,.9,1.):
        t = fraction*math.pi/omega
        amplitude = modes @ (np.exp(-1j*energy*t)*modes[0])
        p3 = float(np.sum(abs(amplitude[29:])**2))
        p = math.sin(omega*t/2)**2
        check = sum(math.comb(n,j)*p**j*(1-p)**(n-j) for j in range(29,n+1))
        np.testing.assert_allclose(p3,check,atol=2e-14)
        visits[str(fraction)] = dict(prob_all_three_ready=p3,
            success_and_ready_with_shared=p3,success_and_ready_with_fresh=p3/2)
    max_pair_difference = 0.
    rows = []
    for u,v in itertools.product((0,1),repeat=2):
        fresh = history(False,u,v,True)
        shared = history(True,u,v,True)
        for pair in itertools.combinations((A,B,C),2):
            max_pair_difference = max(max_pair_difference, float(np.max(abs(
                distribution(fresh,(*pair,R))-distribution(shared,(*pair,R))))))
        match = (bit(INDEX,A)^bit(INDEX,B)^bit(INDEX,C)^v)==bit(INDEX,R)
        witnesses = []
        for name, correlated, vec in (("shared",True,shared),("fresh",False,fresh)):
            p = float(np.sum(abs(vec[match])**2))
            fid = decoded_fidelity(correlated,u,v,False)
            copied = decoded_fidelity(correlated,u,v,True)
            np.testing.assert_allclose([p,fid,copied],[1.,1.,.5] if correlated else [.5,.5,.25])
            witnesses.append(dict(routing=name,parity_matches_reference=p,
                coherent_Bell_fidelity=fid,Bell_fidelity_unread_copy_of_a=copied))
        rows.append(dict(u=u,v=v,readouts=witnesses))
    assert max_pair_difference < 1e-14
    return dict(max_pair_with_reference_difference=max_pair_difference,
                end_readouts=rows,first_pass_one_shot=visits)


def compare(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for key in a: compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        np.testing.assert_allclose(a,b,atol=2e-13)


if __name__=="__main__":
    result=compute()
    if "--check" in sys.argv:
        compare(result,json.loads(OUT.read_text(encoding="utf-8")))
        print("3613 independent OK")
    else:
        OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
