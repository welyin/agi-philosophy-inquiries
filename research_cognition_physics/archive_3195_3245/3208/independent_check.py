"""Neutral fermions on the actual 64-site diamond torus, local anchors and winding thermometry."""
import argparse
from itertools import product
import json
from math import ceil, comb, factorial, log
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
START = json.loads((HERE.parent/"3199/inputs.json").read_text(encoding="utf-8"))
ANCHORS = [3,6,34]
TURNS = list(product([0,1],repeat=3))


def edges():
    side = 4*np.array(START["conventional_box"])
    cells = product(*(range(s) for s in START["conventional_box"]))
    pos = [4*np.asarray(c)+basis for c in cells for basis in START["sublattice_origins"]]
    b_sites = {}
    pairs = []
    for i, a in enumerate(pos.copy()):
        for delta in START["bond_vectors"]:
            dest = a+delta
            label = tuple(dest%side)
            if label not in b_sites:
                b_sites[label] = len(pos)
                pos.append(label)
            pairs.append((i,b_sites[label],np.floor_divide(dest,side)))
    assert len(pos)==64 and len(pairs)==128
    return pairs


def hopping(pairs, turn):
    adj = np.zeros((64,64),dtype=np.int64)
    for i,j,cross in pairs:
        adj[i,j] = adj[j,i] = 1-2*(int(np.dot(cross,turn))%2)
    return adj


def canonical(h, n, temp):
    en, vec = np.linalg.eigh(h)
    w = np.exp(-(en-en[0])/temp)
    prefix = np.zeros((len(w)+1,n+1))
    suffix = np.zeros_like(prefix)
    prefix[:,0] = suffix[:,0] = 1
    for i in range(len(w)):
        prefix[i+1,1:] = prefix[i,1:]+w[i]*prefix[i,:-1]
        j = len(w)-1-i
        suffix[j,1:] = suffix[j+1,1:]+w[j]*suffix[j+1,:-1]
    z = prefix[-1,n]
    occ = np.array([w[i]*np.dot(prefix[i,:n],suffix[i+1,n-1::-1])/z for i in range(len(w))])
    assert abs(occ.sum()-n)<2e-10
    return n*en[0]-temp*np.log(z), np.dot(occ,en), occ @ np.sum(abs(vec[ANCHORS,:])**2,axis=0)


def leading_factor(n):
    return sum((-1)**(l-1)*l**7*comb(64,n-l) for l in range(1,n+1))


def crossing(n, u, matrices):
    h0, h1 = [-matrices[k].astype(float) for k in [0,7]]
    for h in (h0,h1):
        h[ANCHORS,ANCHORS] -= u
    lo, hi = .1, 1.
    def diff(temp):
        return canonical(h1,n,temp)[0]-canonical(h0,n,temp)[0]
    assert diff(lo)>0>diff(hi)
    for _ in range(35):
        mid = (lo+hi)/2
        if diff(mid)>0:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def run():
    bonds = edges()
    matrices = [hopping(bonds,turn) for turn in TURNS]
    zerotraces = [np.trace(np.linalg.matrix_power(matrices[0],j)) for j in range(9)]
    deltas = []
    for a in matrices:
        values = [np.trace(np.linalg.matrix_power(a,j)) for j in range(9)]
        assert values[:8]==zerotraces[:8]
        deltas.append(int(zerotraces[8]-values[8]))
    # Direct power trace for the two-body Fock sector without an occupation-space matrix.
    for a,d in zip(matrices,deltas):
        levels = np.linalg.eigvalsh(a)
        pairs = (levels[:,None] +levels)[np.triu_indices(len(a),k=1)]
        if a is matrices[0]:
            base = np.sum(pairs**8)
        assert abs((base-np.sum(pairs**8))-leading_factor(2)*d)<1e-5
    rows = []
    for n,u in [(2,0.),(4,2.5)]:
        for temp in [.1,.3,1.]:
            thermal = []
            for a in matrices:
                h = -a.astype(float)
                h[ANCHORS,ANCHORS] -= u
                thermal.append(canonical(h,n,temp))
            f,energy,anchor = np.asarray(thermal).T
            relative = f-f[0]
            prob = np.exp(-(f-np.min(f))/temp)
            prob /= prob.sum()
            rows.append(dict(n=n,attraction=u,temperature=temp,
                             delta_free=relative.tolist(), delta_energy=(energy-energy[0]).tolist(),
                             summed_anchor_occupancy=anchor.tolist(),
                             sufficient_shots_000_vs_111_anchor_error_0p05=(
                                 ceil(18*log(20)/(anchor[0]-anchor[-1])**2)
                                 if abs(anchor[0]-anchor[-1])>1e-9 else None),
                             equilibrated_priors=prob.tolist()))
    return dict(round=3208, units="hopping t=1, kB=1", sector_bits=TURNS,
                periodic_minus_sector_traces_at_8=deltas,
                common_single_particle_traces_to_7=list(map(int,zerotraces[:8])),
                canonical_integer_factors={str(n):leading_factor(n) for n in [1,2,4]},
                sign_changing_000_vs_111_temperature=[crossing(2,0.,matrices),crossing(4,2.5,matrices)],
                normalized_partition_leading_coeff_N4=[leading_factor(4)*d/(comb(64,4)*factorial(8))
                                                     for d in deltas], thermal=rows)


def tidy(obj):
    if isinstance(obj, dict):
        return {k:tidy(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):
        return [tidy(x) for x in obj]
    if isinstance(obj,float):
        return 0 if abs(obj)<1e-11 else float(format(obj,".8g"))
    return obj


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    target = HERE/"independent_results.json"
    out = tidy(run())
    if ap.parse_args().check:
        assert out == json.loads(target.read_text(encoding="utf-8"))
        print("3208 independent canonical winding and force checks passed")
    else:
        target.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
