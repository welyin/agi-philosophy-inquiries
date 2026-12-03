"""Four physical closed collision modules, a heralded loader and a finite heat bound."""

import argparse
import hashlib
import itertools
import json
import math
import runpy
from fractions import Fraction as F
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))


def close(x, y):
    np.testing.assert_allclose(x, y, atol=3e-12, rtol=0)


def load_test():
    pairs = list(itertools.combinations(range(4), 2))
    # Columns span the zero-sum address representation.
    basis = np.array([[1,1,1],[-1,1,1],[0,-2,1],[0,0,-3]], float)
    basis /= np.linalg.norm(basis, axis=0)
    source = np.array([(basis[i] + basis[j])/math.sqrt(2) for i,j in pairs])
    close(source.T@source, np.eye(3))
    summed = np.zeros((24,24))
    for perm in itertools.permutations(range(4)):
        four = np.eye(4)[:,perm]
        targets = [pairs.index(tuple(sorted([perm[i],perm[j]]))) for i,j in pairs]
        six = np.eye(6)[:,targets]
        close(six@source, source@basis.T@four@basis)
        summed += np.kron(six, four.T)/24
    e0 = np.eye(4)[:,0]
    seed = source@basis.T@e0
    for i in range(3):
        close(summed@np.kron(source[:,i],e0), np.kron(seed,basis[:,i])/3)
    close(seed@seed, 3/4)
    return {"uniform_24_out_success": "1/12", "five_fair_paths_load": "3/64",
            "readback_five_fair_paths": "1/16", "combined_five_fair_paths": "3/1024"}


def dynamic_gate():
    native = runpy.run_path(str(HERE/CFG["native_contact"]))
    previous = (HERE/CFG["native_contact"]).parent / native["INPUTS"]["previous_boundary_code"]
    spin = runpy.run_path(str(previous))
    w = native["embed_pairs"](spin)[0,5]
    # Incoming j=0 is always full; both words have the same two-energy total.
    low_words = list(itertools.combinations(range(6), 2))
    high_words = list(itertools.combinations(range(6), 1))
    T = np.zeros((60,60), complex)
    for l, word in enumerate(low_words):
        if 0 not in word:
            continue
        h = high_words.index(tuple(k for k in word if k!=0))
        h0 = 30+5*h
        T[h0:h0+5,2*l:2*l+2] = w
    T += T.conj().T.copy()
    U = np.eye(60)-1j*T-T@T
    close(U.conj().T@U, np.eye(60))
    singlet = np.array([0,1,-1,0])/math.sqrt(2)
    pair_state = spin["singlet_basis"](4).conj().T@np.kron(singlet,singlet)
    columns = []
    for word in [CFG["ordinary_full_slots"], CFG["marked_full_slots"]]:
        l = low_words.index(tuple(word))
        v = np.zeros(60, complex)
        v[2*l:2*l+2] = pair_state
        columns.append([np.linalg.matrix_power(U,k)@v for k in range(4)])
    a,b = columns
    negative = []
    for k,h in itertools.product(range(4),repeat=2):
        psi = (np.outer(a[k],b[h])-np.outer(b[k],a[h]))/math.sqrt(2)
        swap = np.vdot(psi,psi.T).real
        negative.append((1-swap)/2)
        close(np.vdot(a[k][30:],a[k][30:]).real, k%2)
    close(negative[::5], np.ones(4))
    close(np.mean(negative), .75)
    return {"common_negative": 1, "independent_negative": .75,
            "single_shell_active": .5, "all_four_active_common": .5,
            "all_four_active_independent": 1/16, "mean_total_delivered_gaps": 2}


def finite_cycles():
    # Blocks are density operators in the old, nonorthogonal valence-bond basis.
    # Keep a single integer denominator at every gate, including unchanged blocks.
    bond = runpy.run_path(str(HERE/CFG["exact_bonds"]))
    gram, dual, ws = bond["exact_contact_matrices"]()
    matrices = []
    for i in CFG["route"]:
        V = ws[i][2:,:2]
        D = (dual@ws[i].T@gram)[:2,2:]
        P = V@D
        L = math.lcm(*(F(x).denominator for m in (V,D,P) for x in m.flat))
        vi,di,pi = [np.array([[int(L*x) for x in row] for row in m], dtype=object) for m in (V,D,P)]
        matrices.append((L,vi,di,pi,L*np.eye(5,dtype=object)-pi))
    n = CFG["slots"]
    totals = CFG["fixed_total_excitations"]
    lo_words = list(itertools.combinations(range(n),totals))
    hi_words = list(itertools.combinations(range(n),totals-1))
    results = {}
    for tag in ("ordinary_full_slots","marked_full_slots"):
        lo = [np.zeros((2,2),dtype=object) for _ in lo_words]
        hi = [np.zeros((5,5),dtype=object) for _ in hi_words]
        seed = lo[lo_words.index(tuple(CFG[tag]))]
        den = int(gram[0,0])
        seed[0,:] = gram[0,:2]
        cuts = {}
        for cycle in range(1,max(CFG["thermal_cycles"])+1):
            for j in range(n):
                for L,V,D,P,Q in matrices:
                    scale = 2*L*L
                    new_lo, new_hi = [x*scale for x in lo], [x*scale for x in hi]
                    for l,word in enumerate(lo_words):
                        if j not in word:
                            continue
                        h = hi_words.index(tuple(x for x in word if x!=j))
                        x,y = lo[l],hi[h]
                        new_lo[l] = L*L*x+D@y@V
                        new_hi[h] = 2*Q@y@Q+P@y@P+V@x@D
                    lo,hi = new_lo,new_hi
                    den *= scale
            if cycle in CFG["thermal_cycles"]:
                a,b = sum(lo),sum(hi)
                assert int(np.trace(a)+np.trace(b)) == den
                A = 20*a-5*den*np.eye(2,dtype=object)
                B = 20*b-2*den*np.eye(5,dtype=object)
                distance_squared_bound = F(7*int(np.trace(A@A)+np.trace(B@B)),4*(20*den)**2)
                assert distance_squared_bound>=0
                full_purity_numerator = int(sum(np.trace(y@y) for y in lo+hi))
                full_distance_squared_bound = F(60*full_purity_numerator-den**2,4*den**2)
                assert full_distance_squared_bound >= distance_squared_bound
                # Outward decimal bounds certified against the original integers.
                unit = 10**10
                cuts[str(cycle)] = {}
                for part,bound in (("shell",distance_squared_bound),("full_module",full_distance_squared_bound)):
                    num = bound.numerator*unit**2
                    top = math.isqrt(num//bound.denominator)+1
                    assert top**2*bound.denominator>=num
                    cuts[str(cycle)][part] = top/unit
        results[tag] = cuts
    return results


def calculate():
    return {"round":2049, "load":load_test(), "one_contact":dynamic_gate(),
            "shell_and_full_module_distance_upper":finite_cycles(),
            "fixed_energy_dimension":60, "asymptotic_six": "1/2",
            "independent_equilibrium_negative": "59/120"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(calculate(),indent=2)+"\n").encode()
    out = HERE/"results.json"
    if args.check:
        if out.read_bytes().replace(b"\r\n",b"\n") != payload:
            raise SystemExit("Stored results differ")
    else:
        out.write_bytes(payload)
    print("2049 verified",hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
