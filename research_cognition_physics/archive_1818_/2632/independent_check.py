"""Independent address-permutation, charge traces, and lost route interference."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from itertools import combinations, permutations, product
from pathlib import Path

import numpy as np


def sign(p):
    return (-1)**sum(a>b for a,b in combinations(p,2))


def determinant(a):
    return sum(sign(p)*math.prod(row[j] for row,j in zip(a,p)) for p in permutations(range(len(a))))


def wedge(indices):
    v = np.zeros((5,)*len(indices))
    for p in permutations(indices):
        v[p] = sign(p)/math.sqrt(math.factorial(len(indices)))
    return v.ravel()


def run():
    # Enumerate all address words, including duplicates, without assuming the subset weight formula.
    p = [F(2,7)]*3+[F(1,14)]*2
    measured = {}
    for k in (2,4):
        counts = {}
        for word in product(range(5), repeat=k):
            diagonal = sum(sign(s) for s in permutations(range(k))
                           if tuple(word[i] for i in s)==word)/math.factorial(k)
            amp = F(round(diagonal*math.factorial(k)),math.factorial(k))
            h = sum(i>=3 for i in word)
            counts[h] = counts.get(h,F(0)) + amp*math.prod(p[i] for i in word)
        measured[k] = [x for _,x in sorted(counts.items()) if x]
    e2,e4 = (sum(measured[k]) for k in (2,4))
    assert e2==F(73,196) and e4==F(11,2401) and e4/e2**2==F(176,5329)
    assert [x/e2 for x in measured[2]]==[F(n,73) for n in [48,24,1]]
    assert [x/e4 for x in measured[4]]==[F(n,11) for n in [8,3]]

    # Project independent named pair blocks onto one four-slot alternating vector.
    left,right = wedge((0,1)),wedge((2,4))
    fwd,rev = np.kron(left,right),np.kron(right,left)
    target = wedge((0,1,2,4))
    a,b = target@fwd,target@rev
    assert np.isclose(a,b) and np.isclose(a*a,1/6)
    for gamma in (0.0,0.5,1.0):
        records = np.array([[1.0,0],[gamma,np.sqrt(1-gamma**2)]])
        for phase in (1,-1):
            prob = np.linalg.norm((a*records[0]+phase*b*records[1])/np.sqrt(2))**2
            assert np.isclose(prob,(1+phase*gamma)/6)
    seed = wedge((0,2))
    rotated = np.diag([-1,-1,1,1,1])
    assert np.isclose(seed@np.kron(rotated,np.eye(5))@seed,0)
    assert np.isclose(abs(seed@np.kron(rotated,rotated)@seed),1)

    # Traces of color and weak Cartan generators over the actual subset weights.
    color, weak, charge = [1,1,-2,0,0], [0,0,0,1,-1], [-2,-2,-2,3,3]
    signed_menu = {(2,1):0,(2,0):1,(4,2):2,(4,1):3,(2,2):4}
    cols = [[0]*6 for _ in range(5)]
    for k in (2,4):
        for subset in combinations(range(5),k):
            c,w,y = [sum(h[i] for i in subset) for h in (color,weak,charge)]
            which = signed_menu[k,sum(i>=3 for i in subset)]
            sums = [c**3,c*c*y,w*w*y,y,y**3,int(w==1)]
            cols[which] = [x+d for x,d in zip(cols[which],sums)]
    rows = list(zip(*cols))
    assert all(sum(r)==0 for r in rows[:5]) and sum(rows[5])%2==0
    minor = determinant([row[:4] for row in rows[:4]])
    assert minor != 0
    # Account for every other nontrivial charged exterior block by complement.
    for k in range(6):
        for s in combinations(range(5),k):
            t = tuple(i for i in range(5) if i not in s)
            assert all(sum(g[i] for i in s)==-sum(g[i] for i in t) for g in (color,weak,charge))
            if k not in (0,5):
                assert (k,sum(i>=3 for i in s)) in signed_menu or (5-k,sum(i>=3 for i in t)) in signed_menu
    return {"weighted_projection_2":str(e2),"weighted_projection_4":str(e4),
            "conditional_pair_merge":str(e4/e2**2),"block_B_count_posterior_2":[str(n/e2) for n in measured[2]],
            "block_B_count_posterior_4":[str(n/e4) for n in measured[4]],
            "ordered_symmetric_antisymmetric_merge":["1/6","1/3","0"],
            "local_mismatched_frame_vs_diagonal_frame":[0,1],
            "raw_cartan_traces_Q_u_d_L_e":rows,"rank_four_minor":minor}


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = run()
    packed = json.dumps(data,sort_keys=True,indent=2)+"\n"
    file = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert json.loads(packed)==json.loads(file.read_text(encoding="utf-8"))
    else:
        file.write_text(packed,encoding="utf-8")
    print("2632 independent",hashlib.sha256(packed.encode()).hexdigest()[:12])
