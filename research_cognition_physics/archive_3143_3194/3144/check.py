"""Exact transposition amplitudes and separate large-N type-IIA decay kinematics."""
import argparse
from collections import Counter
from itertools import combinations, permutations
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def cycle_lengths(p):
    seen = set()
    sizes = []
    for i in range(len(p)):
        if i in seen:
            continue
        x, length = i, 0
        while x not in seen:
            seen.add(x)
            length += 1
            x = p[x]
        sizes.append(length)
    return tuple(sorted(sizes))


def counts_one_rep(partition):
    counts = Counter()
    multiplicities = Counter(partition)
    for a, b in combinations(range(len(partition)), 2):
        rest = [v for j,v in enumerate(partition) if j not in (a,b)]
        n1,n2 = partition[a],partition[b]
        counts[tuple(sorted(rest+[n1+n2]))] += n1*n2
    for n,m in multiplicities.items():
        rest = list(partition)
        rest.remove(n)
        for a in range(1, n//2+1):
            b = n-a
            counts[tuple(sorted(rest+[a,b]))] += m*(n if a!=b else n//2)
    return counts


def transpositions(d):
    n = d["finite_copy_count"]
    states = {p:cycle_lengths(p) for p in permutations(range(n))}
    sizes = Counter(states.values())
    pairs = list(combinations(range(n),2))
    edges = Counter()
    for p,start in states.items():
        for i,j in pairs:
            q = list(p)
            q[i],q[j]=q[j],q[i]
            edges[start,states[tuple(q)]] += 1
    sectors = list(sorted(sizes))
    omega = np.zeros((len(sectors),len(sectors)))
    for i,s in enumerate(sectors):
        formula = counts_one_rep(s)
        for j,t in enumerate(sectors):
            assert edges[s,t] == sizes[s]*formula[t]
            assert edges[s,t] == edges[t,s]
            omega[j,i] = edges[s,t]/math.sqrt(sizes[s]*sizes[t])
    np.testing.assert_allclose(omega,omega.T)
    assert math.isclose(max(np.linalg.eigvalsh(omega)),len(pairs))
    start, end = [tuple(d[k]) for k in ("source_cycle_lengths","destination_cycle_lengths")]
    i,j = sectors.index(start),sectors.index(end)
    terms={str(m): omega[sectors.index(m),i]*omega[j,sectors.index(m)]
           for m in sectors if omega[sectors.index(m),i]*omega[j,sectors.index(m)]}
    # Coherent choice of a transposition, followed by uncomputing/postselecting its control.
    coherent = (sum(terms.values())/len(pairs)**2)**2
    measured = sum(x*x for x in terms.values())/len(pairs)**4
    return {"number_of_label_permutations":len(states), "number_of_classes":len(sizes),
            "source_destination_class_sizes":[sizes[start],sizes[end]],
            "unrescaled_two_step_amplitudes":terms,
            "coherent_two_success_and_target_probability":coherent,
            "intermediate_class_logged_joint_probability":measured,
            "interference_ratio":coherent/measured}


def integral_density(x):
    return 140*(x**4/4-3*x**5/5+x**6/2-x**7/7)


def string_decay(d):
    assert d["decompactified_spacetime_dimension"] == 10
    assert math.isclose(integral_density(1),1.)
    fractions = d["recoil_fractions"]
    mass2 = d["first_massive_parent_alpha_prime_M_squared"]
    recoil = [mass2*x*(1-x) for x in fractions]
    density = [140*(x*(1-x))**3 for x in fractions]
    bins = [integral_density(x+1/12)-integral_density(x-1/12) for x in fractions]
    resid = {}
    # Gamma(-s) has positive residue at s=1. Symmetric differences remove O(ds) bias.
    for t in (-.21,-.48,-.73):
        ds = 2e-5
        samples = []
        for s in [1+ds,1-ds]:
            u = -s-t
            value = math.prod(math.gamma(-x)/math.gamma(1+x) for x in [s,t,u])
            samples.append((s-1)*value)
        resid[str(t)] = sum(samples)/2
        assert abs(resid[str(t)]-1.) < 2e-8
    return {"alpha_prime_recoil_pT_squared":recoil, "labeled_x_density":density,
            "density_ratio_to_first":[v/density[0] for v in density],
            "equal_bins_probability":bins,"equal_bins_ratio_2_to_1":bins[1]/bins[0],
            "scalar_gamma_residue_at_first_massive_pole":resid}


def rounded(v):
    if isinstance(v,dict):
        return {k:rounded(x) for k,x in v.items()}
    if isinstance(v,list):
        return [rounded(x) for x in v]
    return float(format(v,".9g"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    d=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    out=rounded({"labeled_register":transpositions(d),"ten_dimensional_string":string_decay(d)})
    f=HERE/"results.json"
    if args.check:
        assert json.loads(f.read_text(encoding="utf-8")) == out
        print("3144 main OK")
    elif args.write:
        f.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    else:
        print(json.dumps(out,indent=2))
