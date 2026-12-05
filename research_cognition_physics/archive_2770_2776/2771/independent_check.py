"""Recover the symmetric finite-count blind direction by exact row reduction."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path
import numpy as np


def projection_matrix(cutoff):
    pairs = [(i,j) for i in range(cutoff+1) for j in range(i,cutoff+1)]
    observables = [lambda i,j:i, lambda i,j:j, lambda i,j:i+j, lambda i,j:i-j]
    matrix = []
    for read in observables:
        bins = sorted({read(i,j) for i in range(cutoff+1) for j in range(cutoff+1)})
        for outcome in bins:
            matrix.append([F(int(read(i,j)==outcome)+int(i != j and read(j,i)==outcome))
                           for i,j in pairs])
    return pairs, matrix


def exact_null(cutoff):
    pairs, matrix = projection_matrix(cutoff)
    pivots = []
    for col in range(len(pairs)):
        r = len(pivots)
        candidate = next((k for k in range(r,len(matrix)) if matrix[k][col]), None)
        if candidate is None:
            continue
        matrix[r], matrix[candidate] = matrix[candidate], matrix[r]
        divisor = matrix[r][col]
        matrix[r] = [v/divisor for v in matrix[r]]
        for k, row in enumerate(matrix):
            if k != r and row[col]:
                factor = row[col]
                matrix[k] = [x-factor*y for x,y in zip(row,matrix[r])]
        pivots.append(col)
    free = sorted(set(range(len(pairs)))-set(pivots))
    if len(free) != 1:
        return len(free), {}
    direction = [F(int(j==free[0])) for j in range(len(pairs))]
    for r,col in enumerate(pivots):
        direction[col] = -matrix[r][free[0]]
    scale = F(-2)/direction[pairs.index((1,1))]
    return len(free), {pair:scale*x for pair,x in zip(pairs,direction)}


def run():
    assert exact_null(3)[0] == 0
    dim, branch = exact_null(4)
    assert dim == 1
    q = F(4,5)
    prob = lambda i,j:(1-q)**2*q**(i+j)+F(1,125)*branch.get((min(i,j),max(i,j)),0)
    assert min(prob(i,j) for i in range(5) for j in range(5)) > 0
    assert prob(3,3) == F("0.02648576") and prob(1,1) == F("0.0096")
    probes = [lambda i,j:i, lambda i,j:j, lambda i,j:i+j, lambda i,j:i-j]
    for read in probes:
        residue = {}
        for i in range(5):
            for j in range(5):
                key = read(i,j)
                residue[key] = residue.get(key,0) + prob(i,j)-(1-q)**2*q**(i+j)
        assert all(x==0 for x in residue.values())
    m = 1000
    up, down = float(prob(3,3)), float(prob(1,1))
    battery = np.array([1.])
    for _ in range(m):
        battery = np.convolve(battery, np.array([down, 1-up-down, up]))
    nonzero = battery[battery > 0]
    entropy = -float(np.sum(nonzero*np.log(nonzero)))
    work = float(4*np.arange(-m,m+1) @ battery)
    beta = -np.log(float(q))
    assert abs(work-m*4*(up-down)) < 1e-8
    assert 0 < entropy < np.log(2*m+1) < beta*work
    return {"round":2771, "exact_symmetric_kernel_dimensions_for_cuts_3_and_4":[0,dim],
            "upper_triangle_perturbation_at_11_and_33":[str(branch[(1,1)]),str(branch[(3,3)])],
            "p11":str(prob(1,1)),"p33":str(prob(3,3)),
            "battery_entropy_actual_nats":round(entropy,9),
            "mean_work_in_gap_units":round(work,9),
            "net_dimensionless_battery_free_energy":round(float(beta*work-entropy),9)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    blob = (json.dumps(run(), indent=2) + "\n").encode("utf8")
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert path.read_bytes()==blob
    else:
        path.write_bytes(blob)
    print("2771 independent", hashlib.sha256(blob).hexdigest()[:12])
