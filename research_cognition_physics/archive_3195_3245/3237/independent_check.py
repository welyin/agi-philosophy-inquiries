"""A sixth-order hexagon transfer with one flippable off-ring spectator."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent


def defect_energies(side):
    arrows = np.array([1,-1,1,-1,1,-1,side])
    bits = np.array([[(s>>j)&1 for j in range(7)] for s in range(128)])
    flips = bits*arrows
    charges = flips[:,:6]+np.roll(flips[:,:6],1,axis=1)
    charges[:,0] += flips[:,6]
    energies = ((charges**2).sum(axis=1)+flips[:,6]**2)/2
    assert list(np.flatnonzero(energies==0))==[0,63]
    return energies


def sixth_order(energy):
    result = 0.
    for order in itertools.permutations(range(6)):
        prod = 1
        state = 0
        for j in order[:-1]:
            state ^= 1<<j
            prod *= energy[state]
        result += 1/prod
    return result


def diagonal_fourth(energy, state, ratios):
    # Ordered double flip and reverse with four routes, plus normalization
    # for both single intermediates. Identical-index terms cancel in bias.
    total = sum(r**4 for r in ratios)
    for i,j in itertools.combinations(range(7),2):
        u = energy[state^(1<<i)^(1<<j)]
        total += ratios[i]**2*ratios[j]**2*(2-4/u)
    return total


def configuration(t, side, edge_ratio=1.5, external_ratio=1.):
    energy = defect_energies(side)
    ratios = np.array([edge_ratio,1,1,1,1,1,external_ratio])
    h = np.diag(energy)
    ix = np.arange(128)
    for j,r in enumerate(ratios):
        h[ix,ix^(1<<j)] -= t*r
    eig,v = np.linalg.eigh(h)
    low = v[[0,63],:2]
    mat, singular, rot = np.linalg.svd(low,full_matrices=False)
    basis = mat@rot
    heff = (basis*(eig[:2]-eig[0]))@basis.T
    g = -heff[0,1]
    bias = heff[1,1]-heff[0,0]
    ideal_bias = (diagonal_fourth(energy,63,ratios)-diagonal_fourth(energy,0,ratios))*t**4
    expect = -8/3*side*(edge_ratio**2-1)*external_ratio**2*t**4
    assert np.isclose(expect,ideal_bias,rtol=1e-10,atol=2e-22)
    g0 = 252*edge_ratio*t**6
    assert np.isclose(sixth_order(energy),252)
    time = np.pi/(eig[1]-eig[0])
    terminal = v @ (np.exp(-1j*(eig-eig[0])*time)*v[0])
    pair_weight = abs(terminal[[0,63]])**2
    blind_time = np.pi/np.hypot(ideal_bias,2*g0)
    blind_terminal = v @ (np.exp(-1j*(eig-eig[0])*blind_time)*v[0])
    return {"effective_bias":bias,"leading_fourth_bias":ideal_bias,
            "effective_tunnel":g,"leading_sixth_tunnel":g0,
            "low_dressed_flip_peak":(2*g/(eig[1]-eig[0]))**2,
            "measurement_time":time,"initial_bare_to_final_bare_probability":pair_weight[1],
            "all_nonice_bare_configurations_probability_at_time":1-pair_weight.sum(),
            "predeclared_leading_time":blind_time,
            "exact_bare_flip_at_predeclared_time":abs(blind_terminal[63])**2,
            "final_ice_record_probability_in_lowest_state":v[63,0]**2,
            "worst_dressed_subspace_bare_defect_weight":1-singular.min()**2,
            "gap_from_doublet_to_next_level":eig[2]-eig[1]}


def compute():
    results = {}
    for t in (.0125,.025,.05):
        pos = configuration(t,1)
        neg = configuration(t,-1)
        assert np.isclose(pos["effective_tunnel"],neg["effective_tunnel"],rtol=5e-7)
        assert np.isclose(pos["effective_bias"],-neg["effective_bias"],rtol=1e-7)
        symmetric = configuration(t,1,edge_ratio=1.0)
        assert abs(symmetric["effective_bias"])<1e-13
        closed = configuration(t,1,external_ratio=0.)
        assert abs(closed["effective_bias"])<1e-13
        results[str(t)] = {"positive_spectator":pos,"negative_spectator":neg,
                           "equal_hexagon_edges":symmetric,"same_hexagon_closed_side":closed}
    return results


def rounded(obj):
    if isinstance(obj,dict):
        return {k:rounded(v) for k,v in obj.items()}
    return float(f"{obj:.8g}")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    out=rounded(compute())
    dest=HERE/"independent_results.json"
    if p.parse_args().check:
        ref=json.loads(dest.read_text(encoding="utf8"))
        def check(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:
                    check(a[k],b[k])
            else:
                assert np.isclose(a,b,rtol=2e-5,atol=1e-12),(a,b)
        check(out,ref)
    else:
        dest.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print("3237 independent: fourth-order detuning, sixth-order tunnel and complete 128-state transfer checked")
