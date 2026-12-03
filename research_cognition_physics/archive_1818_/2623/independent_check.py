"""Check the center of the two generations using explicit invariant tensors."""
import argparse
import cmath
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parity(seq):
    return (-1)**sum(a>b for i,a in enumerate(seq) for b in seq[i+1:])


def epsilon(seq):
    return parity(seq) if len(set(seq)) == len(seq) else 0


def rank_integer(rows):
    m = [list(map(Fraction,row)) for row in rows]
    r = 0
    for j in range(len(m[0])):
        piv = next((i for i in range(r,len(m)) if m[i][j]),None)
        if piv is None:
            continue
        m[r],m[piv] = m[piv],m[r]
        for i in range(r+1,len(m)):
            if m[i][j]:
                v = m[i][j]/m[r][j]
                m[i] = [a-v*b for a,b in zip(m[i],m[r])]
        r += 1
        if r == len(m):
            break
    return r


def pairings(items):
    if not items:
        yield []
        return
    a,*rest = items
    for pos,b in enumerate(rest):
        for pairs in pairings(rest[:pos]+rest[pos+1:]):
            yield [(a,b)]+pairs


def invariant_ranks():
    slots = tuple(range(6))
    triples = [[i for i in seq] for seq in itertools.combinations(slots,3) if 0 in seq]
    cuts = [(s,[i for i in slots if i not in s]) for s in triples]
    def gram(partitions,dim):
        rows=[]
        for ps in partitions:
            row=[]
            for indices in itertools.product(range(dim),repeat=6):
                row.append(math.prod(epsilon([indices[j] for j in t]) for t in ps))
            rows.append(row)
        return [[sum(x*y for x,y in zip(a,b)) for b in rows] for a in rows]
    return [rank_integer(gram(cuts,3)),rank_integer(gram(list(pairings(list(slots))),2))]


def givens(n,a,b,angle,phase):
    g = [[complex(i == j) for j in range(n)] for i in range(n)]
    g[a][a] = g[b][b] = math.cos(angle)
    g[b][a] = cmath.exp(1j*phase)*math.sin(angle)
    g[a][b] = -g[b][a].conjugate()
    return g


def mm(a,b):
    return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]


def determinant(m):
    return sum(parity(perm)*math.prod(row[j] for row,j in zip(m,perm))
               for perm in itertools.permutations(range(len(m))))


def phase_povm(d,step):
    # Mean probability of reporting the true k for a uniform path superposition.
    z = cmath.exp(2j*math.pi/5)
    probs = [[abs(sum(z**((k-report)*j*step) for j in range(d)))**2/(5*d)
              for report in range(5)] for k in range(5)]
    assert all(abs(sum(row)-1)<1e-12 for row in probs)
    return sum(probs[k][k] for k in range(5))/5


def run():
    a = mm(givens(3,0,1,.67,.4),givens(3,1,2,.83,-.3))
    b = givens(2,0,1,.58,.73)
    roots = [cmath.exp(2j*math.pi*k/5) for k in range(5)]
    vectors=[]
    for z in roots:
        x = [[z*a[i][j]*b[h][l].conjugate() for j in range(3) for l in range(2)]
             for i in range(3) for h in range(2)]
        color = [[z**(-2)*v for v in row] for row in a]
        weak = [[z**3*v for v in row] for row in b]
        d6,d3,d2 = (determinant(g) for g in (x,color,weak))
        assert abs(d6-z**6)<1e-12 and abs(d3-z**(-6))<1e-12 and abs(d2-z**6)<1e-12
        assert abs(z**(-2)-z**3)<1e-12
        vectors.append([round(d6.real,10),round(d6.imag,10)])
    rr = invariant_ranks()
    assert rr == [5,5]
    selected = [0,1,2,5,6,11,12,17,18,23,24]
    success = []
    for n in selected:
        d = min(5,n//6+1)
        success.append(round(phase_povm(d,6),10))
        assert abs(success[-1]-d/5)<1e-12
    for j in range(25):
        for l in range(25):
            value = sum(cmath.exp(2j*math.pi*h*(j-l)/6) for h in range(6))/6
            assert abs(value-((j-l)%6 == 0))<2e-14
    return {"invariant_dimension":{"color":rr[0],"weak":rr[1],"old_six":math.prod(rr)},
            "old_determinant_or_new_pair_signed_real_imag":vectors,
            "old_positive_passes":selected,"optimal_worst_case_success":success,
            "minimum_passes_for_full_read":{"old_X":24,"new_triplet_only":12,"new_doublet_only":8},
            "center_exponents":{"six_old_X":6,"three_new_color":-6,"two_new_weak":6},
            "single_block_visibility_0p8_example":(1+.8)/5}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = json.dumps(run(),sort_keys=True,ensure_ascii=False,indent=2)+"\n"
    dest = HERE/"independent_results.json"
    if args.check:
        if dest.read_text(encoding="utf-8-sig") != result:
            raise SystemExit("2623 independent results mismatch")
    else:
        dest.write_bytes(result.encode())
    print("2623 independent",hashlib.sha256(result.encode()).hexdigest()[:12])
