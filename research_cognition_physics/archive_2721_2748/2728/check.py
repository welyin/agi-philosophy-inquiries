"""Enumerate finite contact words and propagate the clocked cargo on real crossed rails."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))


def b(point):
    t, x = point
    return 2*t+x, t+2*x


def inverse(point):
    t,x = point
    return Fraction(2*t-x,3), Fraction(2*x-t,3)


def is_menu(t,x):
    return t.denominator == 1 and x.denominator == 1 and t>=abs(x)


def advance(rails, pos, move):
    if move==0:
        return pos
    here, there = 2*pos, 2*(pos+move)
    for a,b_rail in ((here,there+1),(here+1,there)):
        old = rails[a].copy()
        rails[a] = -1j*rails[b_rail]
        rails[b_rail] = -1j*old
    # Physical within-cell full exchange fixes the reversed destination encoding.
    old=rails[there].copy()
    rails[there] = -1j*rails[there+1]
    rails[there+1] = -1j*old
    return pos+move


def holders(clock_horizon, labels):
    pos = {j:2*j+(1-j)//2 for j in labels}
    history = [pos.copy()]
    for n in range(clock_horizon):
        for j in labels:
            if (n-j)%2==0:
                pos[j]+=1
        history.append(pos.copy())
    return history


def word_check(word,badges):
    depth=len(word)
    shift=3*depth+1
    rails=np.zeros((4*shift+2,2),dtype=complex)
    # A fresh Bell cargo supplies a spectator-sensitive channel test on the logical qubit.
    initial=np.array([[0,1],[1j,0]],dtype=complex)/np.sqrt(2)
    rails[2*shift:2*shift+2]=initial
    pos, micro, x, pulses=shift,0,0,0
    for step_idx,symbol in enumerate(word,1):
        for move in SPEC["macro_micro_words"][symbol+1]:
            pos=advance(rails,pos,move)
            micro+=1
            pulses+=int(move!=0)
        x+=symbol
        assert (micro,pos-shift)==b((step_idx,x))
        assert badges[micro][x]==pos-shift
        assert (micro-x)//2==step_idx
        assert np.allclose(rails[2*pos:2*pos+2],(-1)**pulses*initial)
        assert np.isclose(np.linalg.norm(rails),1)
    return micro


def evaluate():
    H=SPEC["endpoint_horizon"]
    menu={(0,0)}
    for n in range(1,H+1):
        for _,x in tuple(item for item in menu if item[0]==n-1):
            for d in SPEC["original_each_tick"]:
                menu.add((n,x+d))
    assert menu=={(t,x) for t in range(H+1) for x in range(-t,t+1)}
    source_atoms=[np.array([1,x]) for x in (-1,0,1)]
    accepted=[]
    for permutation in itertools.permutations(range(3)):
        a,w,c=(source_atoms[i] for i in permutation)
        if np.array_equal(a+c,2*w):
            accepted.append(list(permutation))
    image={point for point in menu if is_menu(*inverse(point))}
    assert image=={(t,x) for t,x in menu if (t+x)%3==0}
    depth=SPEC["word_depth"]
    badges=holders(3*depth,range(-depth,depth+1))
    words=list(itertools.product((-1,0,1),repeat=depth))
    spans=[word_check(w,badges) for w in words]
    return {"round":2728, "checked_endpoint_pairs":len(menu), "lifted_pairs":len(image),
            "primitive_permutations":accepted,"classical_controlled_word_count":len(words),
            "actual_intermediate_delivery_checks":len(words)*depth,
            "min_max_microticks_at_macro_depth":[min(spans),max(spans)],
            "first_right_service_proposed_origin":[str(x) for x in inverse((1,1))],
            "minimum_first_service_timing_discrepancy":"2/3"}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(evaluate(),ensure_ascii=False,indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        assert path.read_bytes()==raw
    else:
        path.write_bytes(raw)
    print("2728 verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
