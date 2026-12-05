"""Cross-cut ranks, a paid six-axis challenge and a finite accuracy bound."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def moment(powers):
    if any(i % 2 for i in powers):
        return 0.
    n = sum(powers)
    return math.prod(math.prod(range(i-1,0,-2)) for i in powers)/math.prod(range(n+1,0,-2))


def moment_rank(h):
    powers = [(i,j,2*h-i-j) for i in range(2*h+1) for j in range(2*h-i+1)]
    gram = np.array([[moment(tuple(x+y for x,y in zip(a,b))) for a in powers] for b in powers])
    assert np.linalg.eigvalsh(gram)[0] > 1e-11
    rank = np.linalg.matrix_rank(gram)
    assert rank == (h+1)*(2*h+1)
    return int(rank)


def heat_table(heat):
    phi = (1+np.sqrt(5))/2
    axes = np.array([[0,1,phi],[0,-1,phi],[1,phi,0],[-1,phi,0],[phi,0,1],[phi,0,-1]])/np.sqrt(1+phi**2)
    table = heat**2*(1+2*(axes @ axes.T)**2)/15
    eig = np.linalg.eigvalsh(table)
    assert np.allclose(eig[:5],heat**2*8/75) and np.isclose(eig[5],heat**2*2/3)
    return {"joint_heat_diagonal":float(table[0,0]), "joint_heat_off_diagonal":float(table[0,1]),
            "smallest_singular_value":float(eig[0]), "sufficient_entrywise_absolute_error":float(eig[0]/6)}


def binned(n,bins,heat):
    # For this moderate-size check each integrand has degree <= 4n. Gaussian
    # quadrature is exact in exact arithmetic. Boundaries split the latent bin.
    nodes, weights = np.polynomial.legendre.leggauss(2*n+1)
    k = np.arange(n+1)
    choose = np.array([float(math.comb(n,i)) for i in k])
    estimate = np.minimum(bins-1,(bins*np.sqrt(k/(n*heat))).astype(int))
    probs = np.zeros((bins,bins))
    err = 0.
    for true_bin in range(bins):
        t = (true_bin+(nodes+1)/2)/bins
        w = weights/(2*bins)
        p = heat*t[:,None]**2
        pmf = choose*p**k*(1-p)**(n-k)
        grouped = np.column_stack([pmf[:,estimate==i].sum(axis=1) for i in range(bins)])
        assert np.allclose(grouped.sum(axis=1),1)
        probs += grouped.T @ (w[:,None]*grouped)
        err += w @ (1-grouped[:,true_bin])
    tv = .5*np.abs(probs-np.eye(bins)/bins).sum()
    assert tv <= 2*err+1e-11 and np.isclose(probs.sum(),1)
    return {"one_half_bin_error":float(err),"two_half_TV_from_uniform_shared_label":float(tv)}


def compute():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    old = json.loads((HERE/cfg["reader"]).read_bytes())
    a = float(Fraction(old["successful_business_weight"]))
    g = json.loads((HERE/cfg["thermal"]).read_bytes())["heat_bath_initial_ground_probability"]
    assert np.isclose(json.loads((HERE/cfg["source"]).read_bytes())["parallel_orthogonal_fresh_given_ready_clicks"][0],a)
    heat = g*a
    rank = [moment_rank(i) for i in range(1,6)]
    sample = cfg["finite_certificate"]
    bins, n, d = sample["bins"], sample["trials_per_half"], sample["memory_dimension"]
    bin_bound = 2*(bins-1)*math.sqrt(math.pi/(n*heat))
    lower = max(0.,1-math.sqrt(d/bins)-bin_bound)
    assert lower > .14
    tiny = cfg["quadrature_example"]
    outputs = {"per_aligned_pair_heat":heat, "rank_for_h_1_to_5":rank,
               "quantum_memory_lower_bound":[math.ceil(math.sqrt(r)) for r in rank],
               "same_axis_two_heat_parallel":heat**2/5, "same_axis_two_heat_orthogonal":heat**2/15,
               "independent_axes_two_heat":heat**2/9, "six_setting_test":heat_table(heat),
               "four_bins_finite_bound":{"trials_per_half":n, "programs_total":4*n,
                   "target_TV_from_uniform_label_at_most":bin_bound,
                   "any_qubit_source_same_test_TV_at_least":lower},
               "small_complete_binomial_table_check":binned(tiny["trials_per_half"],tiny["bins"],heat)}
    return json.loads(json.dumps(outputs),parse_float=lambda x:round(float(x),11))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    raw = (json.dumps(compute(),indent=2)+"\n").encode()
    path = HERE/"results.json"
    if args.check or path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Stored finite-memory results differ")
    else:
        with path.open("xb") as out:
            out.write(raw)
    print("2378",hashlib.sha256(raw).hexdigest()[:12])
