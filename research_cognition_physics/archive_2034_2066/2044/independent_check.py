"""Three genuine thermal contacts with all two-slot marginals fixed."""

import argparse
import hashlib
import itertools
import json
import math
import runpy
from fractions import Fraction as F
from functools import cache
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
WORDS = list(itertools.product(range(2), repeat=3))
ROUTES = (0, 1, 4)
BASE = {w: 2**sum(w) * 5**(3-sum(w)) for w in WORDS}


@cache
def trace_projectors(word):
    """Trace in the six-spin singlet of a word of (1 - swap(k,5))/2."""
    total = 0
    for use_swap in itertools.product((False, True), repeat=len(word)):
        perm = list(range(6))
        for i, active in zip(word, use_swap):
            if active:
                perm[i], perm[5] = perm[5], perm[i]
        # The permutation trace on weight 0 minus that on weight 1.
        fixed = [sum(set(group) == {perm[j] for j in group} for group in itertools.combinations(range(6), m))
                 for m in (3, 2)]
        total += (-1)**sum(use_swap) * (fixed[0] - fixed[1])
    return F(total, 2**len(word))


def exact_slopes():
    i, j, k = ROUTES
    t, a = F(1, 4), F(7, 20)
    second = [(a, (i,j)), (a, (j,i)), (-a*(1+t), (j,))]
    third = [(-a*(1-t), (k,))]
    for coeff, w in second:
        third.extend([(-coeff, (k,) + w), (-coeff, w + (k,)), (coeff, (k,) + w + (k,))])
    return [sum(c * trace_projectors(prefix + w) for c, w in third)
            for prefix in [()] + [(m,) for m in range(5)]]


def quantum_outputs():
    old = runpy.run_path(str(HERE.parent / "../archive_1818_1854/1823/check.py"))
    boundary = runpy.run_path(str(HERE.parent / "../archive_1818_1854/1823" / old["INPUTS"]["previous_boundary_code"]))
    routes = old["embed_pairs"](boundary)
    vs = [routes[i, 5] for i in range(5)]
    gates = [old["contact"](vs[i], math.pi / 2) for i in ROUTES]
    ref = np.diag([.25]*2 + [.1]*5)
    by_word = {}
    for word in WORDS:
        state = ref.copy()
        for b, u in zip(word, gates):
            delivered = float(b)
            old_six = np.trace(state[2:,2:]).real
            state, returned = old["effective"]([u], delivered, state)
            new_six = np.trace(state[2:,2:]).real
            np.testing.assert_allclose(new_six-old_six, delivered-returned[1,1], atol=1e-12)
        six = state[2:,2:]
        by_word[word] = [np.trace(six).real] + [np.trace(v.conj().T @ six @ v).real for v in vs]
    blocks = [u.reshape(7,2,7,2) for u in gates]
    def offdiag(x, y):
        state = ref.copy()
        for u, b, c in zip(blocks,x,y):
            state = sum(u[:,r,:,b] @ state @ u[:,r,:,c].conj().T for r in (0,1))
        return state
    cross = offdiag((0,1,0),(0,0,1)) - offdiag((1,1,0),(1,0,1))
    ps = [v @ v.conj().T for v in vs]
    quarter = np.eye(5) + (1j-1)*ps[0]
    obs = [np.eye(5)] + ps + [quarter.conj().T @ ps[2] @ quarter]
    rows = []
    for c in (1, 1j):
        shape = (c*cross + (c*cross).conj().T)[2:,2:]
        rows.append([np.trace(o @ shape).real for o in obs])
    return by_word, rows


def inverse(a):
    n = a.shape[0]
    aug = np.concatenate((a, np.eye(n, dtype=int)), axis=1)
    aug = np.vectorize(F, otypes=[object])(aug)
    for j in range(n):
        i = next(i for i in range(j,n) if aug[i,j])
        aug[[j,i]] = aug[[i,j]]
        aug[j] = aug[j] / aug[j,j]
        for i in range(n):
            if i != j:
                aug[i] = aug[i] - aug[i,j] * aug[j]
    return aug[:,n:]


def exact_coherent():
    """Independent noncrossing valence basis. Rephase the six-leg space by -i."""
    def pairings(sites):
        if not sites:
            return [[]]
        return [[(sites[0],sites[j])] + l + r for j in range(1,len(sites),2)
                for l in pairings(sites[1:j]) for r in pairings(sites[j+1:])]
    def columns(n, links):
        return np.array([[math.prod(x[b]-x[a] for a,b in row) for row in links]
                         for x in itertools.product((0,1), repeat=n)], dtype=int)
    four, six = (columns(n, pairings(list(range(n)))) for n in (4,6))
    dual = inverse(six.T @ six) @ six.T
    gram = np.zeros((7,7), dtype=object)
    gram[:2,:2], gram[2:,2:] = four.T @ four, F(1,2)*(six.T @ six)
    inv = inverse(gram)
    def adj(a):
        return inv @ a.T @ gram
    data, projections = {}, []
    for site in range(5):
        old = [i for i in range(5) if i != site]
        v = np.zeros((7,7),dtype=object)
        v[2:,:2] = dual @ columns(6,[p+[(site,5)] for p in pairings(old)])
        p = v @ adj(v)
        projections.append(p[2:,2:])
        six_mask = np.diag([0,0,1,1,1,1,1])
        data[site] = [[np.eye(7,dtype=int)-p, v], [-adj(v), six_mask]]
    def channel(x,y):
        state = np.diag([F(1,4)]*2+[F(1,10)]*5)
        for site,b,c in zip(ROUTES,x,y):
            op = data[site]
            state = sum(op[r][b] @ state @ adj(op[r][c]) for r in (0,1))
        return state
    raw = channel((0,1,0),(0,0,1)) - channel((1,1,0),(1,0,1))
    real, imag = (raw + adj(raw))[2:,2:], (raw - adj(raw))[2:,2:]
    p, q = projections[0], projections[2]
    complement = np.eye(5,dtype=int)-p
    obs_real = complement @ q @ complement + p @ q @ p
    obs_imag = complement @ q @ p - p @ q @ complement
    obs = [np.eye(5,dtype=int)] + projections
    assert all(np.trace(o @ imag) == 0 for o in obs)
    return [[np.trace(o @ real) for o in obs] + [np.trace(obs_real @ real)],
            [F(0)]*6 + [-np.trace(obs_imag @ imag)]]


def calculate():
    slopes = exact_slopes()
    baseline = [F(1,2)] + [F(1,5)]*5
    assert slopes == [F(-49,160), F(-35,128), F(21,128), F(-63,640), F(-63,640), F(-49,160)]
    by_word, quantum_coherent = quantum_outputs()
    exact = exact_coherent()
    np.testing.assert_allclose(quantum_coherent, np.array(exact, dtype=float), rtol=0, atol=3e-12)
    assert exact[0][0] == 0 and exact[0][2] == F(-7,20) and exact[1][-1] == F(-7,16)
    results = {}
    for shift in (-20, -4, 0, 4, 8):
        counts = {w: n+(-1)**sum(w)*shift for w, n in BASE.items()}
        assert min(counts.values()) >= 0 and sum(counts.values()) == 343
        assert sum(n*sum(w) for w,n in counts.items()) == 294
        for i,j in itertools.combinations(range(3), 2):
            for x,y in itertools.product((0,1), repeat=2):
                assert sum(n for w,n in counts.items() if (w[i],w[j])==(x,y)) == 7 * (2 if x else 5) * (2 if y else 5)
        predicted = [b + F(shift,343)*s for b,s in zip(baseline,slopes)]
        actual = sum(n*np.array(by_word[w])/343 for w,n in counts.items())
        np.testing.assert_allclose(actual, list(map(float,predicted)), atol=3e-12, rtol=0)
        delta = predicted[0] - F(1,2)
        assert predicted[2] == F(1,5) - F(15,28)*delta
        resource = sum(n/343 * math.log(n/BASE[w]) for w,n in counts.items() if n)
        results[str(shift)] = {"six":str(predicted[0]), "middle_cold":str(predicted[2]),
                               "shell_gain_over_gap":str(delta), "fuel_total_correlation_nats":round(resource,12),
                               "eight_word_counts":list(counts.values())}
    return {"word_order":["".join(map(str,w)) for w in WORDS],
            "integer_sectors_343":results, "initial_six": "1/2", "initial_cold":"1/5",
            "third_order_slopes_six_then_five_star_returns":[str(x) for x in slopes],
            "six_extreme_difference":"1/40", "return_middle_extreme_difference":"3/224",
            "equal_energy_coherence_real_and_imag_slopes_six_then_five_and_phased":[[str(a) for a in row] for row in exact],
            "max_coherence_abs":"20/343", "imag_pair_phase_reader_difference":"5/98",
            "real_pair_middle_cold_difference":"2/49"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    output = HERE / "independent_results.json"
    if args.check:
        if json.loads(output.read_bytes()) != result:
            raise SystemExit("Independent three-contact results differ")
    else:
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
