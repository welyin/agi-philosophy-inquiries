"""Project independently specified fast tetrahedral spins and test two core exchanges."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
OLD = runpy.run_path(str(HERE / CFG["positive_hop_test"]))
EDGES = OLD["EDGES"]
START = OLD["START"]
VEC = np.array(OLD["RAW"]["bond_vectors"]) / np.sqrt(3)
STARS = {b: sorted((i for i, edge in enumerate(EDGES) if b == edge[1]),
                   key=lambda i: i % 4) for b in range(32, 64)}
assert all([i % 4 for i in star] == list(range(4)) for star in STARS.values())


def local(bits, b):
    return sum(((bits >> e) & 1) << i for i, e in enumerate(STARS[b]))


def tables(vertices):
    spinors = {}
    for m in range(1, 15):
        v = sum((vertices[i] for i in range(4) if m >> i & 1), start=np.zeros(3))
        x, y, z = v / np.linalg.norm(v)
        if z < -1 + 1e-12:
            spinors[m] = np.array([0., 1.])
        else:
            spinors[m] = np.array([1+z, x+1j*y]) / np.sqrt(2*(1+z))
    return {(m, n): np.vdot(spinors[n], spinors[m]) for m in spinors for n in spinors
            if m.bit_count() == n.bit_count() and (m ^ n).bit_count() == 2}


def local_amp(x, b, i, j, overlaps):
    m = local(x, b)
    return overlaps[m, m ^ (1 << (i % 4)) ^ (1 << (j % 4))]


def branch(gates, order, overlaps, initial):
    x = initial
    by_star = {}
    endpoints = []
    records = []
    for arm in order:
        stars_used = set()
        for i, j in gates[arm]:
            b = EDGES[i][1]
            assert EDGES[j][1] == b and b not in stars_used
            stars_used.add(b)
            w = local_amp(x, b, i, j, overlaps)
            by_star[b] = by_star.get(b, 1) * w
            x = OLD["swap"](x, [(i, j)])
            assert x is not None
        records.append(x)
        endpoints.append([i for i, q in enumerate(OLD["charge"](x)[:32]) if q == -2])
    return by_star, records, endpoints


def branch_comparison(gates, overlaps, initial):
    l, x, le = branch(gates, (0,1,2), overlaps, initial)
    r, y, re = branch(gates, (2,1,0), overlaps, initial)
    assert x[-1] == y[-1]
    assert le == [[6,21],[6,16],[16,21]] and re == [[3,21],[3,16],[16,21]]
    ratios = {b: r[b]/l[b] for b in l}
    return ratios, x, y, np.prod(list(l.values())), np.prod(list(r.values()))


def oriented_sum(gates, order):
    """Independent rival scalar rule in the two-occupied local sector."""
    x, count = START, 0
    for j in order:
        for a, b in gates[j]:
            site = EDGES[a][1]
            m = local(x, site)
            if m.bit_count() == 2:
                i, k = a % 4, b % 4
                c = next(v for v in range(4) if v != i and m >> v & 1)
                d = next(v for v in range(4) if v not in (i, k, c))
                perm = (i, k, c, d)
                count += (-1)**sum(perm[l] > perm[r] for l in range(4) for r in range(l+1,4))
            x = OLD["swap"](x, [(a, b)])
    return count


def complement_test(ov):
    """All nonzero three-hop routes from an occupied pair to its complement."""
    two = [m for m in range(16) if m.bit_count() == 2]
    total = 0
    for start in two:
        for first in two:
            for second in two:
                route = [start, first, second, 15-start]
                steps = list(zip(route, route[1:]))
                if not all(edge in ov for edge in steps):
                    continue
                dual = [15-m for m in reversed(route)]
                a = np.prod([ov[edge] for edge in steps])
                b = np.prod([ov[edge] for edge in zip(dual,dual[1:])])
                assert np.isclose(b/a, -1)
                total += 1
    assert total == 48
    return total


def local_spectrum(ov):
    masks = [3, 5, 9]  # three configurations sharing port zero
    w = np.prod([ov[masks[i],masks[(i+1)%3]] for i in range(3)])
    h = np.zeros((3,3), complex)
    for i in range(3):
        for j in range(3):
            if i != j:
                h[j,i] = ov[masks[i], masks[j]]
    return [float(np.angle(w)/np.pi), float(abs(w))], np.linalg.eigvalsh(h)


def propagate(psi, bonds, diagonal, time):
    norm = max(abs(diagonal)) + sum(max(abs(w)) for _, _, w in bonds)
    splits = max(1, math.ceil(norm * time/2))
    for _ in range(splits):
        term = psi.copy()
        total = term.copy()
        for k in range(1,25):
            acted = diagonal[:,None] * term
            for rows, cols, w in bonds:
                acted[rows] += w[:,None] * term[cols]
            term = (-1j*time/(splits*k)) * acted
            total += term
        psi = total
    return psi


def finite(gates, ov, left, right):
    pairs = [tuple(ij) for group in gates for ij in group]
    states, ind = [START], {START: 0}
    for s in states:
        for i, j in pairs:
            if (s>>i ^ s>>j) & 1:
                x = s ^ (1<<i) ^ (1<<j)
                if x not in ind:
                    ind[x] = len(states)
                    states.append(x)
    bonds = []
    for i, j in pairs:
        b = EDGES[i][1]
        cols = [k for k, s in enumerate(states) if (s>>i ^ s>>j)&1]
        rows = [ind[states[k] ^ (1<<i) ^ (1<<j)] for k in cols]
        ws = [local_amp(states[k], b, i, j, ov) for k in cols]
        bonds.append((np.array(rows), np.array(cols), np.array(ws)))
    diag = np.array([OLD["bare_energy"](s) - OLD["bare_energy"](START) for s in states])
    out = []
    for tau in CFG["time_per_interval"]:
        psi = np.zeros((len(states),2), complex)
        psi[0,:] = 1
        for k in range(3):
            psi = propagate(psi,bonds,diag,tau)
            if k < 2:
                for j, wanted in enumerate((left[k], right[k])):
                    value = psi[ind[wanted], j]
                    psi[:, j] = 0
                    psi[ind[wanted], j] = value
        u, v = psi[ind[left[2]], :]
        bright, dark = abs((u+v)/2)**2, abs((u-v)/2)**2
        out.append({"tau": tau, "joint_bright": float("%.8g"%bright),
                    "joint_dark": float("%.8g"%dark),
                    "conditional_dark": round(dark/(bright+dark),8)})
    return len(states), out


def compute():
    ov = tables(VEC)
    face, spectrum = local_spectrum(ov)
    assert np.isclose(abs(face[0]), .25)
    physical = (OLD["INP"]["hops_of_arrow_units"], CFG["new_hops"])
    mask = OLD["arrow_mask"](OLD["INP"]["unknown_old_spectator"])
    data = {}
    for k, gates in enumerate(physical):
        assert all(OLD["matching_count"](arm) == 1 for arm in gates)
        ratio, left, right, u, v = branch_comparison(gates, ov, START)
        assert np.allclose(v/u, 1) and np.allclose([ratio[43], ratio[61]], [-1,-1])
        rel = {str(b): round(float(abs(np.angle(w))/np.pi),7) for b,w in ratio.items()
               if abs(w - 1) > 1e-9}
        dim, windows = finite(gates, ov, left, right)
        # Disjointness of the original spectator is checked separately for each path.
        overlaps_old = sorted({i for arm in gates for ij in arm for i in ij if mask>>i&1})
        partner = {}
        if not overlaps_old:
            _,_,_,u2,v2 = branch_comparison(gates,ov,START^mask)
            partner = {"branch_amplitude_multiplier_modulus":round(float(abs(u2/u)),8),
                       "relative_spectator_phase_in_pi":round(float(np.angle(u2/u)/np.pi),8),
                       "same_multiplier_on_both_histories":bool(np.allclose(u2/u,v2/v))}
        comp = oriented_sum(gates, (2,1,0)) - oriented_sum(gates,(0,1,2))
        assert abs(comp) == (12 if k == 0 else 0)
        safe = [19,37,26,62,24,60]
        safe_mask = OLD["arrow_mask"](safe)
        assert OLD["charge"](START ^ safe_mask) == OLD["charge"](START)
        active_b = {EDGES[i][1] for group in gates for i,j in group}
        assert not set(safe[1::2]) & active_b
        data[["original","rerouting"][k]] = {
            "chiral_scalar_rule_relative_exponent_at_phi_pi_over_12": comp,
            "untouched_partner_ring_vertices": safe,
            "relative_factors_in_pi_by_star":rel, "net_exchange_sign": 1,
            "product_of_local_overlap_moduli":round(float(abs(u)),10),
            "active_dimension":dim, "finite_windows":windows,
            "original_spectator_overlapping_edges":overlaps_old, "spectator":partner}
    return {"three_hop_complement_pairs_tested":complement_test(ov),
            "local_face_phase_over_pi_and_modulus": [round(v,9) for v in face],
            "three_configuration_spectrum_over_g":spectrum.round(8).tolist(),"junctions":data}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    evidence = compute()
    path = HERE / "results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == evidence
    else:
        path.write_text(json.dumps(evidence,indent=2) + "\n",encoding="utf-8")
