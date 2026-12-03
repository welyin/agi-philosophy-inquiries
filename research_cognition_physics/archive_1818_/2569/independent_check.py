"""Observable signed heat with uncertain routing material in the original six stores."""
import argparse
import hashlib
import itertools
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path


RULES = (
    ((0,1,2),(0,2,1),(1,0,2)),  # positive track
    ((3,4,5),(2,0,1),(1,2,0)),  # negative track
    ((0,1,3,4),(1,1,1,1),(0,2,2,0)),
    ((0,3),(1,1),(0,2)),         # physical thermal contact W
    ((1,4),(1,1),(2,0)),         # second station check
)


def gate(word, rule):
    sites,side_a,side_b = RULES[rule]
    source = tuple(word[i] for i in sites)
    if source not in (side_a,side_b):
        return word
    target = side_b if source==side_a else side_a
    out = list(word)
    for i,z in zip(sites,target):
        out[i]=z
    return tuple(out)


def station(word):
    return tuple(word[i]+word[i+3] for i in range(3))


def shell(word):
    a,b,c = station(word)
    return a+b+c==6 and b+2*c==6


def partition():
    unused={w for w in itertools.product(range(3),repeat=6) if shell(w)}
    assert len(unused)==35
    blocks=[]
    while unused:
        stack=[min(unused)]
        unused.remove(stack[0])
        block=[]
        while stack:
            w=stack.pop()
            block.append(w)
            for rule in range(len(RULES)):
                z=gate(w,rule)
                if z in unused:
                    unused.remove(z)
                    stack.append(z)
        blocks.append(block)
    return blocks


def tag(word):
    moved=gate(word,0)
    ruler=station(moved)[0]
    assert gate(moved,0)==word
    toggled=gate(word,4)
    moved=gate(toggled,0)
    rechecked=station(moved)[0]
    assert gate(gate(moved,0),4)==word
    return (ruler,rechecked)


def run():
    blocks=partition()
    rows=[]
    dark=[]
    for l1,l2 in itertools.product(range(3),repeat=2):
        a=(1,l1,l2,1,2-l1,2-l2)
        b=gate(a,3)
        assert b==(0,l1,l2,2,2-l1,2-l2)
        block=next(x for x in blocks if a in x)
        blind=all(station(w)==(2,2,2) for w in block)
        before,after=tag(a),tag(b)
        differences=tuple(y-x for x,y in zip(before,after))
        assert set(differences)<=set((0,1)) and (any(differences) != blind)
        for src,out in ((a,b),(b,a),(a,a),(b,b)):
            diff={y-x for x,y in zip(tag(src),tag(out))}-{0}
            q=out[3]-src[3]
            assert not diff or diff=={q}
        label=f"{l1}{l2}"
        if blind:
            dark.append(label)
        rows.append({"positive_tail":label,"block_size":len(block),
                     "constant_station_totals_throughout_block":blind,
                     "before_two_returned_tags_for_11":list(before),
                     "after_two_returned_tags_for_02":list(after)})
    known=len(rows)-len(dark)
    return {"round":2569,"energy6_dipole6_shell_size":sum(map(len,blocks)),
            "component_size_histogram":dict(sorted(Counter(map(len,blocks)).items())),
            "signed_receipts":rows,"forever_blind_tails":dark,
            "visible_tails":known,
            "uniform_full_swap_zero_wrong_signature_fraction":str(Fraction(known,9)),
            "uniform_full_swap_best_always_guess_fraction":str(Fraction(known,9)+Fraction(len(dark),18))}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    raw=(json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    out=Path(__file__).with_name("independent_results.json")
    if p.parse_args().check:
        if raw!=out.read_bytes():
            raise SystemExit("stored results differ")
    else:
        out.write_bytes(raw)
    print("2569 independent",hashlib.sha256(raw).hexdigest()[:12])
