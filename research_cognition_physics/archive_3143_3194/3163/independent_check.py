"""Explicit generic-rank witness on the toric covering family, without main-code input."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np


PRIME = 97
ROOT = pow(5, 8, PRIME)
HYPERSURFACE_COEFFICIENTS = [2, 5, 7, 11, 17]
KEPT = (0, 2, 6, 8, 9, 10)
HERE = Path(__file__).resolve().parent


def rotated(e, shift):
    shift %= 12
    return e[-shift:] + e[:-shift] if shift else e


def basis(rays, degree):
    points = np.asarray(list(product(range(-2, 3), repeat=4)))
    exponents = points @ rays.T + degree
    return sorted(tuple(map(int, e)) for e in exponents if min(e) >= 0)


def rref(matrix, reduced=False):
    a = np.array(matrix, dtype=np.int64) % PRIME
    pivots = []
    for col in range(a.shape[1]):
        row = len(pivots)
        if row == len(a):
            break
        candidates = np.flatnonzero(a[row:, col])
        if not len(candidates):
            continue
        selected = row + candidates[0]
        a[[row, selected]] = a[[selected, row]]
        a[row] = a[row] * pow(int(a[row, col]), -1, PRIME) % PRIME
        rows = np.arange(len(a)) if reduced else np.arange(row+1, len(a))
        rows = rows[(rows != row) & (a[rows, col] != 0)]
        a[rows] = (a[rows] - a[rows, col, None]*a[row]) % PRIME
        pivots.append(col)
    return a, pivots


def run():
    assert pow(ROOT, 12, PRIME)==1 and all(pow(ROOT,n,PRIME)!=1 for n in (2,3,4,6))
    hexagon = [(1,0),(1,1),(0,1),(-1,0),(-1,-1),(0,-1)]
    raw_rays = [(*v,0,0) for v in hexagon] + [(0,0,*v) for v in hexagon]
    cycle = [1,9,2,10,3,11,4,12,5,7,6,8]
    rays = np.array([raw_rays[i-1] for i in cycle])
    assert all(not np.any(np.array([pow(ROOT,-a*i,PRIME) for i in range(12)])@rays % PRIME)
               for a in (*KEPT,3,4))
    one = np.ones(12,dtype=int)
    sections = basis(rays,one)
    double = basis(rays,2*one)
    index = {e:i for i,e in enumerate(sections)}
    target = {e:i for i,e in enumerate(double)}
    orbits = sorted({min(rotated(e,s) for s in range(12)) for e in sections})
    orbit_coeff = dict(zip(orbits,HYPERSURFACE_COEFFICIENTS,strict=True))
    f = np.array([orbit_coeff[min(rotated(e,s) for s in range(12))] for e in sections])
    numerator = [e for e in sections if e[0]>0]  # z_1 Phi_1
    generators = {}
    for a in (*KEPT,3,4):
        matrix = np.zeros((len(sections),len(numerator)),dtype=np.int64)
        for j,e in enumerate(numerator):
            for s in range(12):
                matrix[index[rotated(e,s)],j] += pow(ROOT,-a*s,PRIME)
        generators[a] = matrix % PRIME
    # Only the invariant Euler vector can map to a nonzero multiple of f.
    constraints = np.vstack([np.column_stack((generators[a],-f if a==0 else 0*f)) for a in KEPT])
    reduced, pivots = rref(constraints, reduced=True)
    free = [i for i in range(len(numerator)+1) if i not in pivots]
    z = np.zeros(len(numerator)+1,dtype=np.int64)
    z[free] = [(i**3+11*i+8)%PRIME for i in range(1,len(free)+1)]
    z[pivots] = -reduced[:len(pivots),free]@z[free] % PRIME
    assert len(free)==11 and not np.any(constraints@z%PRIME)
    assert all(np.any(generators[a]@z[:-1]%PRIME) for a in (3,4))
    # Multiply Phi_i by every ambient section of L+D_i in the Cox ring.
    # Then adjoin f*H^0(L) to test the rank on the hypersurface quotient.
    plus = one.copy()
    plus[0] += 1
    source_basis = basis(rays,plus)
    cols = []
    for shift in range(12):
        phi = [rotated((e[0]-1, *e[1:]),shift) for e in numerator]
        for src in source_basis:
            s = rotated(src,shift)
            vec = np.zeros(len(double),dtype=np.int64)
            for h,coeff in zip(phi,z[:-1]):
                vec[target[tuple(x+y for x,y in zip(h,s))]] += coeff
            cols.append(vec)
    ideal = []
    for s in sections:
        vec = np.zeros(len(double),dtype=np.int64)
        for e,b in zip(sections,f):
            vec[target[tuple(x+y for x,y in zip(s,e))]] += b
        ideal.append(vec)
    _, pivot_ideal = rref(np.array(ideal).T)
    _, pivot_total = rref(np.array(ideal + cols).T)
    assert len(double)==361 and len(pivot_total)==361 and len(pivot_ideal)==49
    return {'prime':PRIME,'primitive_order_12':ROOT,'orbit_coefficients':HYPERSURFACE_COEFFICIENTS,
            'Euler_characters_annihilated_on_X':list(KEPT),'Euler_other_characters_nonzero':[3,4],
            'L_sections':len(sections),'L_plus_single_divisor_sections':len(source_basis),
            'independent_equivariance_constraints_including_f_multiple':len(pivots),
            'solution_dimension':len(free),'representative_first_component_coefficients_mod_p':list(map(int,z)),
            'ambient_2L_dimension':len(double),'rank_f_times_L':len(pivot_ideal),
            'rank_after_adding_all_Phi_products':len(pivot_total),
            'rank_H0_GL_to_H0_Lsquared_on_X':len(pivot_total)-len(pivot_ideal)}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    results=run()
    file=HERE/'independent_results.json'
    if args.check:
        assert json.loads(file.read_text(encoding='utf-8'))==results
        print('3163 independent OK')
    else:
        file.write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
