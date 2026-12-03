"""Finite neutral energy readings identify a homogeneous SU(3) pair Hamiltonian."""
import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def row(n, m):
    return [n, m, n*(n-1)//2, m*(m-1)//2, n*m]


def eliminate(rows):
    """Row reduction with attached identity for inversion and signed determinant."""
    size = len(rows)
    aug = [[F(x) for x in values] + [F(i == j) for j in range(size)]
           for i, values in enumerate(rows)]
    pivotrow, det = 0, F(1)
    for j in range(len(rows[0])):
        k = next((k for k in range(pivotrow, size) if aug[k][j]), None)
        if k is None:
            continue
        if k != pivotrow:
            aug[k], aug[pivotrow] = aug[pivotrow], aug[k]
            det *= -1
        v = aug[pivotrow][j]
        det *= v
        aug[pivotrow] = [x/v for x in aug[pivotrow]]
        for i in range(size):
            if i != pivotrow:
                c = aug[i][j]
                aug[i] = [x-c*y for x, y in zip(aug[i], aug[pivotrow])]
        pivotrow += 1
        if pivotrow == size:
            break
    return pivotrow, det, [line[len(rows[0]):] for line in aug]


def singlets(n, m):
    reps = Counter({(0, 0): 1})
    for conjugate in [False]*n+[True]*m:
        new = Counter()
        for (p, q), count in reps.items():
            if conjugate:
                p, q = q, p
            for a, b in ((p+1,q), (p-1,q+1), (p,q-1)):
                if min(a, b) >= 0:
                    new[(b,a) if conjugate else (a,b)] += count
        reps = new
    assert sum(k*(p+1)*(q+1)*(p+q+2)//2 for (p,q), k in reps.items()) == 3**(n+m)
    return reps[(0,0)]


def pair(i, j, same):
    # K_same = (SWAP - I/3)/2; K_mixed = I/6 - 3*|Omega><Omega|/2.
    indices = np.indices((3,)*3).reshape(3,-1).T
    kernel = np.zeros((27,27))
    for column, state in enumerate(indices):
        if same:
            dest = state.copy()
            dest[i], dest[j] = state[j], state[i]
            kernel[np.ravel_multi_index(dest,(3,)*3),column] += .5
            kernel[column,column] -= 1/6
        else:
            kernel[column,column] += 1/6
            if state[i] == state[j]:
                for color in range(3):
                    dest = state.copy()
                    dest[i] = dest[j] = color
                    kernel[np.ravel_multi_index(dest,(3,)*3),column] -= .5
    return kernel


def triple(same_g, mixed_g, time):
    identity = np.eye(27)
    a, b, c = pair(0,1,True), pair(0,2,False), pair(1,2,False)
    total = 4*identity+2*(a+b+c)
    hamiltonian = same_g*a+mixed_g*(b+c)
    # Eigenvalues 4/3,10/3,16/3 for 3, bar6, 15.
    fund = ((total-10/3*identity) @ (total-16/3*identity))/8
    swap = 2*a+identity/3
    energies = []
    for sign in (1,-1):
        proj = fund @ ((identity+sign*swap)/2)
        assert np.allclose(proj@proj,proj) and np.isclose(np.trace(proj),3)
        energy = np.trace(hamiltonian@proj)/3
        assert np.allclose(hamiltonian@proj, energy*proj)
        energies.append(energy)
    # Fourth actual carrier is the inert return partner of carrier 2 (index 1).
    state = np.zeros((3,3,3,3))
    for i in range(3):
        for j in range(3):
            state[i,j,i,j] = 1/3
    vals, vecs = np.linalg.eigh(hamiltonian)
    original = state.reshape(27,3)
    overlap = np.sum(np.abs(vecs.T@original)**2*np.exp(-1j*vals*time)[:,None])
    probability = abs(overlap)**2
    gap = same_g-mixed_g
    assert np.isclose(energies[0]-energies[1],gap)
    assert np.isclose(probability,1-8/9*np.sin(gap*time/2)**2)
    return {"same_minus_mixed":gap,"projector_ranks":[3,3],
            "two_original_pair_return":round(float(probability),10)}


def calculate():
    config = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    words = config["neutral_words"]
    rows = [row(*w) for w in words]
    rank, det, inv = eliminate(rows)
    assert rank == 5 and abs(det) == 81
    short = [row(n,m) for n in range(5) for m in range(5-n)
             if n+m and singlets(n,m)]
    assert len(short) == 4 and eliminate(short)[0] == 4
    # Blind direction for all neutral returns of length four or less.
    blind = [-1,1,1,-1,0]
    assert all(sum(x*y for x,y in zip(r,blind)) == 0 for r in short)
    assert sum(x*y for x,y in zip(rows[-1],blind)) == 3
    predicted = {}
    for n,m in config["holdout_words"]:
        weights = [sum(x*inv[i][j] for i,x in enumerate(row(n,m))) for j in range(5)]
        assert all(sum(weights[i]*rows[i][j] for i in range(5)) == row(n,m)[j]
                   for j in range(5))
        predicted[f"{n},{m}"] = [str(x) for x in weights]
    gplus,gminus,mixed = config["pair_couplings_probe"]
    time = config["phase_probe_time_over_hbar"]
    return {"round":2343,"scalar_rank":rank,"determinant":int(det),
            "depth_four_rank":4,"invisible_scalar_direction_through_four":blind,
            "neutral_tests":[{"word":[n,m],"singlets":singlets(n,m),
                              "flat_success":str(F(singlets(n,m),3**(n+m)))} for n,m in words],
            "scalar_inverse":[[str(x) for x in line] for line in inv],
            "holdout_weights_in_registered_order":predicted,
            "colored_doublets_read_with_neutral_partner":[triple(gplus,mixed,time),
                                                        triple(gminus,mixed,time)],
            "positive_four_body_exception":{"shape":[2,2],"dimension":27,
                "parent_dimensions":[27,10,8],"flat_parent_holdout_shift_per_lambda":"3/5"}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    out = json.dumps(calculate(), ensure_ascii=False,indent=2)+"\n"
    target = HERE/"results.json"
    if args.check:
        assert json.loads(target.read_bytes()) == json.loads(out)
    else:
        with target.open("x",encoding="utf-8") as stream:
            stream.write(out)
    print("2343",sha256(out.encode()).hexdigest()[:12])
