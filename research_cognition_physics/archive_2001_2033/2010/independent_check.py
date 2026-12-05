"""One physical passage of a fixed-mode descendant, tested by the old six-leaf source."""

import argparse
import hashlib
from itertools import combinations
import json
from math import comb
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
D = 3


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)


def tidy(x):
    return round(float(x), 12) + 0.


def compression(k):
    # Project the first k slots faithfully. Outside that subspace use the first slot.
    code = np.eye(D)[:k]
    fallback = [np.outer(np.eye(k)[0], np.eye(D)[a]) for a in range(k, D)]
    return [code, *fallback], code.T


def dephasing(c):
    z = abs(c)
    phase = c / z if z else 1.
    correction = np.diag([1., phase])
    # True environment overlaps produce c on the upper off-diagonal.
    env = np.array([[1., c.conjugate()], [0., np.sqrt(max(0., 1-z*z))]], complex)
    operators = [np.diag(row) for row in env]
    for matrix in (np.ones((2, 2)), np.array([[.6, .2j], [-.2j,.4]])):
        out = sum(op @ matrix @ op.conj().T for op in operators)
        close(out[0,1], c*matrix[0,1])
        close((correction @ out @ correction.conj().T)[0,1], z*matrix[0,1])
    return [correction @ op for op in operators]


def conditioned_subsets(k):
    # Address labels are transmitted; subset coherences survive each heralded measurement.
    return [np.diag([a in group for a in range(D)]).astype(float)/np.sqrt(comb(D-1,k-1))
            for group in combinations(range(D), k)]


def readout(ops, prepared):
    close(sum(op.conj().T @ op for op in ops), np.eye(D))
    weight = np.linalg.norm(prepared)**2
    # The existing six-leaf return click has vector prepared in the accepted block.
    all_roots = sum(abs(np.vdot(prepared, op @ prepared))**2 for op in ops)
    norm = sum(abs(np.trace(op))**2 for op in ops)/(D*D)
    close(all_roots, weight**2*norm)
    return {"choi_F":tidy(norm), "per_full_ready_root":tidy(all_roots)}


def calculate():
    old = runpy.run_path(str(HERE.parent / "2009" / "independent_check.py"))
    tree, _, _ = old["prepared_leaf_pairs"](1)
    prepared = old["block"](tree, 1)
    close(prepared, prepared[0,0]*np.eye(D))
    close(np.linalg.norm(prepared)**2, 3/8)
    output = {}
    for k in (1, 2, 3):
        encode, decode = compression(k)
        no_message = readout([decode @ op for op in encode], prepared)
        classical = readout(conditioned_subsets(k), prepared)
        close(no_message["choi_F"], (k/D)**2)
        close(classical["choi_F"], k/D)
        output[str(k)] = {"no_extra_message": no_message, "subset_fully_announced": classical}
    encode, decode = compression(2)
    noise = []
    for overlap in (0., .5, .3+.4j, -.64j, 1.):
        fixed = dephasing(overlap)
        measurement = readout([decode @ stage @ op for stage in fixed for op in encode], prepared)
        close(measurement["choi_F"], (2+2*abs(overlap))/9)
        announced = []
        for group in combinations(range(D), 2):
            two_rows = np.eye(D)[list(group)]
            announced.extend(two_rows.T @ stage @ two_rows/np.sqrt(2) for stage in fixed)
        with_subset = readout(announced, prepared)
        close(with_subset["choi_F"], (1+abs(overlap))/3)
        noise.append({"environment_overlap":[tidy(overlap.real),tidy(overlap.imag)],
                      "fixed_pass":measurement, "with_announced_subset":with_subset})
    # Equal endpoint charge and final electric flux do not tell three coherently accessible
    # arrival paths from three externally copied, orthogonal time tags.
    fully_labeled = np.eye(3)
    coherent = np.ones((3,3))
    history = {}
    for tag, gram in (("coherent",coherent),("leaves_orthogonal_time_tags",fully_labeled)):
        vals, vec = np.linalg.eigh(gram)
        operators = [np.diag(np.sqrt(max(0,x))*vec[:,i]) for i,x in enumerate(vals) if x>1e-14]
        history[tag] = readout(operators, prepared)
    return {"single_admitted_sector":3/8, "same_return_factor":3/8,
            "fixed_mode_k":output, "unread_branch_record":noise, "three_time_modes":history}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2)+"\n").encode("utf-8")
    path = HERE / "independent_results.json"
    if args.check:
        if path.read_bytes() != data:
            raise SystemExit("2010 independent comparison differs")
    else:
        path.write_bytes(data)
    print("2010 independent", hashlib.sha256(data).hexdigest()[:12])
