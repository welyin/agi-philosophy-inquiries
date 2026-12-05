"""Gauge-invariant collection probabilities on the actual finite tensor states."""
import argparse
import hashlib
from itertools import combinations, permutations, product
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def invariant_dim(q, m):
    numerator = math.factorial(q*m) * math.prod(math.factorial(j) for j in range(q))
    denominator = math.prod(math.factorial(m+j) for j in range(q))
    assert numerator % denominator == 0
    return numerator // denominator


def singlets(q, m):
    n = q*m
    words = [w for w in product(range(q), repeat=n)
             if all(w.count(a) == m for a in range(q))]
    rows = {}
    # Annihilate every simple raising operator on the zero-weight material words.
    for col, w in enumerate(words):
        for k, a in enumerate(w):
            if a:
                target = (a, w[:k] + (a-1,) + w[k+1:])
                if target not in rows:
                    rows[target] = np.zeros(len(words))
                rows[target][col] += 1
    if not rows:
        return words, np.eye(len(words))
    raising = np.stack(list(rows.values()))
    values, vecs = np.linalg.eigh(raising.T @ raising)
    kernel = vecs[:, abs(values) < 1e-8]
    assert np.allclose(raising @ kernel, 0)
    assert kernel.shape[1] == invariant_dim(q, m)
    return words, kernel


def packet_map(q, upper, lower, subset):
    high_words, high = upper
    low_words, low = lower
    low_index = {word: idx for idx, word in enumerate(low_words)}
    contraction = np.zeros((len(low_words), len(high_words)))
    for col, w in enumerate(high_words):
        colors = [w[i] for i in subset]
        if len(set(colors)) != q:
            continue
        inversions = sum(a > b for idx, a in enumerate(colors) for b in colors[idx+1:])
        rest = tuple(a for i, a in enumerate(w) if i not in subset)
        contraction[low_index[rest], col] = (-1)**inversions / math.sqrt(math.factorial(q))
    product_map = contraction @ high
    k = low.T @ product_map
    assert np.allclose(product_map, low @ k)
    assert np.allclose(k @ k.T, np.eye(k.shape[0]))
    return k


def six_site_test(q):
    m = 6 // q
    high = singlets(q, m)
    low = singlets(q, m-1)
    d, r = high[1].shape[1], low[1].shape[1]
    schedule = list(combinations(range(1, 6), q))
    maps = [packet_map(q, high, low, s) for s in schedule]
    effects = np.stack([k.T @ k for k in maps])
    mean = effects.mean(axis=0)
    p = r/d
    assert np.allclose(mean, p*np.eye(d))
    assert np.allclose(np.linalg.eigvalsh(effects[0]), [0]*(d-r)+[1]*r)
    # Public subset and accepted collection; source originally maximally entangled.
    add_back = sum(np.trace(e)**2 for e in effects) / (len(maps)*d*d)
    assert np.isclose(add_back, p*p)
    # Keeping the address coherent also keeps the full d-dimensional quantum input.
    coherent = np.vstack(maps)/math.sqrt(len(maps)*p)
    assert np.allclose(coherent.T @ coherent, np.eye(d))
    return {"neutral_sector_dimension": d, "remaining_dimension": r,
            "subsets_omitting_anchor": len(maps), "any_input_reception_probability": p,
            "public_address_original_partner_conditional_return": round(add_back/p,10),
            "joint_original_partner_and_reception_per_launch": round(add_back,10)}


def thermal_chain(q, cfg):
    levels = np.arange(1, cfg["capacity_packets"]+1)
    mult = np.array([invariant_dim(q,int(m)) for m in levels], dtype=float)
    r = cfg["excited_over_ground"]
    pg, pe = 1/(1+r), r/(1+r)
    transition = np.eye(len(levels))
    for i, angle in enumerate(cfg["edge_angles"]):
        t = math.sin(angle)**2
        up = pe*t
        down = pg*t*mult[i]/mult[i+1]
        transition[i,i+1] = up
        transition[i+1,i] = down
        transition[i,i] -= up
        transition[i+1,i+1] -= down
    assert transition.min() >= 0
    assert np.allclose(transition.sum(axis=1), 1)
    eq = mult*r**(levels-1)
    eq /= sum(eq)
    assert np.allclose(eq @ transition,eq)
    assert np.allclose(eq[:,None]*transition,(eq[:,None]*transition).T)
    spec, vec = np.linalg.eig(transition.T)
    independent = vec[:,np.argmin(abs(spec-1))].real
    assert np.allclose(independent/independent.sum(), eq)
    ratios = mult[1:]/mult[:-1]
    return {"multiplicities": mult.astype(int).tolist(), "forward_over_reverse_conditional": list(ratios),
            "stationary_fraction": eq.round(10).tolist(),
            "next_over_first_area_increment_needed_for_constant_s": round(math.log(ratios[1])/math.log(ratios[0]),10)}


def determinant_joint_read():
    # Use all 720 signed assignments of the actual six-site determinant from round 2535.
    state = np.zeros((3,)*6 + (2,)*6)
    def sign(w):
        return (-1)**sum(a>b for i,a in enumerate(w) for b in w[i+1:])
    for perm in permutations(range(6)):
        index = tuple(i//2 for i in perm) + tuple(i%2 for i in perm)
        state[index] = sign(perm)/math.sqrt(math.factorial(6))
    after_color = np.zeros_like(state)
    for order in permutations(range(3)):
        after_color += sign(order)*state.transpose(list(order)+list(range(3,12)))/6
    def weak_norm(wave, i, j):
        projected = (wave - wave.swapaxes(6+i, 6+j))/2
        return float(np.sum(projected**2))
    color_rate = float(np.sum(after_color**2))
    weak_rate = weak_norm(state, 0, 4)
    inside, outside = weak_norm(after_color, 1,2), weak_norm(after_color,1,4)
    product_rate = color_rate*weak_rate
    assert np.allclose([color_rate, weak_rate, inside, outside, product_rate],
                       [1/5, 2/5, 0, 2/15, 2/25])
    return {"three_site_color_probability": round(color_rate,10),
            "two_site_weak_probability": round(weak_rate,10),
            "one_root_joint_pair_inside_color_triple": round(inside,10),
            "one_root_joint_pair_crossing_color_triple": round(outside,10),
            "independently_resupplied_marginals_joint_either_pair": round(product_rate,10)}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    results={str(q): {"six_actual_sites":six_site_test(q),"resource_chain":thermal_chain(q,cfg)}
             for q in cfg["fundamental_dimensions"]}
    results["original_six_site_source"] = determinant_joint_read()
    data=(json.dumps(results,indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)
    print("2572 main", hashlib.sha256(data).hexdigest()[:12])
