"""Three-electron Hubbard spin spectra from independently calibrated four-site charge data."""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def single_hop(mask, source, dest):
    if not mask & (1 << source) or mask & (1 << dest):
        return None
    lower, upper = sorted((source, dest))
    between = mask & ((1 << upper) - (1 << (lower + 1)))
    return mask ^ (1 << dest) ^ (1 << source), (-1 if between.bit_count() % 2 else 1)


class Spectrum:
    def __init__(self, bonds, onsite):
        upmask = 0b01010101
        basis = [i for i in range(256) if i.bit_count() == 3 and (i & upmask).bit_count() == 2]
        polar = [i for i in range(256) if i.bit_count() == 3 and (i & upmask).bit_count() == 3]
        self.occ = np.array([[(i >> (2*j) & 1) + (i >> (2*j+1) & 1) for j in range(4)] for i in basis])
        self.doubles = self.occ == 2
        self.onsite = np.asarray(onsite)
        self.bond_ops = []
        raising = np.zeros((len(polar), len(basis)))
        for j, state in enumerate(basis):
            for site in range(4):
                new = single_hop(state, 2*site+1, 2*site)
                if new:
                    raising[polar.index(new[0]),j] += new[1]
        _, singular, vt = np.linalg.svd(raising, full_matrices=True)
        assert np.allclose(singular, math.sqrt(3))
        self.high, self.low = vt[:4].T, vt[4:].T
        for left, right in bonds:
            hop = np.zeros((len(basis), len(basis)))
            for j, state in enumerate(basis):
                for spin in (0,1):
                    new = single_hop(state, 2*left+spin, 2*right+spin)
                    if new:
                        hop[basis.index(new[0]), j] = -new[1]
            self.bond_ops.append(hop + hop.T)
        self.bond_ops = np.asarray(self.bond_ops)

    def sector_spectra(self, t, onsite_potential=(0,0,0,0)):
        kinetic = np.tensordot(t, self.bond_ops, axes=1)
        H = kinetic + np.diag(self.doubles @ self.onsite + self.occ @ onsite_potential)
        assert np.max(np.abs(self.high.T @ H @ self.low)) < 1e-9
        return [np.linalg.eigvalsh(q.T @ H @ q) for q in (self.low, self.high)]

    def levels(self, t, onsite_potential=(0,0,0,0)):
        return [float(s[0]) for s in self.sector_spectra(t, onsite_potential)]

    def gap(self, t, potentials=(0,0,0,0)):
        low, high = self.levels(t, potentials)
        return low - high

    def mixing_bound(self, t_upper, u_min):
        # Monotone entrywise positive majorants in the occupation basis.
        major = np.tensordot(t_upper, np.abs(self.bond_ops), axes=1)
        doublon = np.any(self.doubles, axis=1)
        pq = major[np.ix_(~doublon, doublon)]
        qq = major[np.ix_(doublon, doublon)]
        coupling = float(np.linalg.norm(pq, ord=2))
        denominator = u_min - float(np.linalg.norm(qq, ord=2))
        assert denominator > 0
        return coupling**2 / denominator


def kinetic_gap_bound(lower, upper):
    # The positive expression for lambda_0-lambda_(2pi/3) avoids subtraction.
    a = sum(t**2 for t in upper)
    b = lower[0] * lower[2]
    c = lower[1] * lower[3]
    d0 = a                    # sqrt(A^2-4(B-C)^2) <= A
    d1 = math.sqrt(max(0, a*a-4*(b*b+c*c+b*c)))
    denom = (d0+d1) * (math.sqrt(a) + math.sqrt((a+d1)/2))
    return 6 * b * c / denom


def certify_ring(model, menu, u_min, splits):
    limits = [np.linspace(t-e, t+e, splits+1) for t,e in zip(menu["t"],menu["t_error"])]
    cells = [list(zip(lim[:-1], lim[1:])) for lim in limits]
    kinetic = min(kinetic_gap_bound(*zip(*cell)) for cell in itertools.product(*cells))
    mixing = model.mixing_bound([t+e for t,e in zip(menu["t"],menu["t_error"])], u_min)
    return {"lower_hardcore_gap": kinetic, "upper_finite_U_gap_loss": mixing,
            "lower_finite_U_gap": kinetic - mixing}


def root(func, left, right):
    fl = func(left)
    assert fl * func(right) < 0
    for _ in range(48):
        mid = (left + right) / 2
        if fl * func(mid) <= 0:
            right = mid
        else:
            left, fl = mid, func(mid)
    return (left + right) / 2


def evaluate(data):
    model = Spectrum(data["bonds"], data["onsite_U"])
    u_min = min(x-e for x,e in zip(data["onsite_U"], data["onsite_U_halfwidths"]))
    menus = {}
    for key, menu in data["menus"].items():
        low, high = model.levels(menu["t"])
        menus[key] = {"lowest_doublet": low, "lowest_quartet": high, "spin_gap": low-high}
        ls, hs = model.sector_spectra(menu["t"])
        kt = data["electron_thermal_energy_approx"]
        lo = min(low, high)
        zl = 2 * sum(np.exp(-(ls - lo) / kt))
        zh = 4 * sum(np.exp(-(hs - lo) / kt))
        menus[key]["equilibrium_quartet_weight_for_comparison_only"] = float(zh / (zl + zh))
        flipped = list(menu["t"])
        flipped[0] *= -1
        menus[key]["spin_gap_with_pi_loop_phase_same_local_calibration"] = model.gap(flipped)
        if menu["t"][1] > 0:
            menus[key]["box_certificate"] = certify_ring(model, menu, u_min, data["subdivisions"])
    assert menus["ring"]["spin_gap"] > menus["weakened"]["spin_gap"] > 0 > menus["open"]["spin_gap"]

    t = list(data["menus"]["open"]["t"])
    def gap_for_bond(value):
        t[1] = value
        return model.gap(t)
    threshold = root(gap_for_bond, 0, 10)

    scan = data["generic_detuning_scan"]
    detuning = np.array(scan["signed_site_energies_at_M"])
    scans = {}
    for common in [scan["common_t"] + sign * scan["quoted_typical_t_halfwidth"] for sign in (-1,0,1)]:
        def gap(p):
            return model.gap([common]*4, (1-p)*detuning)
        lo, hi = root(gap, 0.85, 1), root(gap, 1, 1.15)
        scans[str(common)] = {"p_roots": [lo, hi], "width": hi-lo, "spin_gap_at_N": gap(1)}

    return {"three_charge_menus": menus,
            "residual_open_bond_crossing_central_other_parameters": threshold,
            "symmetric_generic_detuning": scans,
            "published_peak_separation_approx": max(scan["reported_fast_pulse_peaks_p"])-min(scan["reported_fast_pulse_peaks_p"]),
            "allowed_three_charge_quartet_energy_shift_from_two_spin_signs": [menus["open"]["spin_gap"], menus["ring"]["spin_gap"]]}


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(x,b[k]) for k,x in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-9,abs_tol=2e-9)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    opts=parser.add_mutually_exclusive_group(required=True)
    opts.add_argument("--write", action="store_true")
    opts.add_argument("--check", action="store_true")
    args=parser.parse_args()
    out=evaluate(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if args.write:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    else:
        assert same(out,json.loads(path.read_bytes()))
        print("2985: three-electron spectra, closed-loop gap bounds and detuning roots checked")
