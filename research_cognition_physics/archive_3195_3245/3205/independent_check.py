"""Ordinary permutation characters for two and three unit-charge constituents."""
import argparse
from itertools import permutations
import json
from math import factorial
from pathlib import Path


def cycle_count(perm):
    unused=set(range(len(perm)))
    count=0
    while unused:
        count+=1
        i=next(iter(unused))
        while i in unused:
            unused.remove(i)
            i=perm[i]
    return count


def calculate():
    compatible=[(c,w) for c in range(3) for w in range(2) if (2*c+3*w+1)%6==0]
    assert compatible==[(1,1)]
    cases = {}
    for orbit in ("one_orbital","mixed_orbital_doublet","all_distinct_site_orderings"):
        sums=[0,0]
        table=[]
        for perm in permutations(range(3)):
            cycles=cycle_count(perm)
            sign=(-1)**(3-cycles)
            # Unique color singlet is alternating. Fully symmetric weak spin 3/2 has dimension 4.
            internal=sign*(2**cycles-4)
            if orbit=="one_orbital":
                space=1
            elif orbit=="mixed_orbital_doublet":
                space=sum(i==k for i,k in enumerate(perm))-1
            else:
                space=factorial(3) if cycles==3 else 0
            sums[0]+=internal*space
            sums[1]+=sign*internal*space
            table.append([list(perm),sign,internal,space])
        assert all(k%6==0 for k in sums)
        cases[orbit]={"symmetric_rank":sums[0]//6,"antisymmetric_rank":sums[1]//6,
                      "character_rows":table}
    return {"allowed_triality_weak_parity_for_unit_plus":list(compatible[0]),
            "minus_two_one_orbital_color_triplet_weak_singlet":[3,0],
            "plus_three_color_singlet_weak_doublet":cases,
            "pair_color_casimir_correlator_target":-2/3,
            "pair_weak_casimir_correlator_target":-3/4,
            "three_weak_pair_sum_doublet_or_quartet":[-3/4,3/4]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        assert result==json.loads(Path(__file__).with_name("independent_results.json").read_bytes())
    else:
        print(json.dumps(result,indent=2))
