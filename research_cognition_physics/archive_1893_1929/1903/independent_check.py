"""Inclusive Born spectral lines on the registered periodic cube, hbar=c=m_K=1."""

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from pathlib import Path


HERE = Path(__file__).resolve().parent
GRID = 10**12


@lru_cache(None)
def vectors(n):
    radius = math.isqrt(n)
    return tuple(p for p in itertools.product(range(-radius, radius + 1), repeat=3)
                 if sum(x*x for x in p) == n)


def root_interval(n):
    lo = math.isqrt(n * GRID**2)
    return lo, lo if lo**2 == n * GRID**2 else lo + 1


@lru_cache(None)
def sums_of_three(norms):
    counts = Counter({(0, 0, 0): 1})
    for n in norms:
        new = Counter()
        for (i, j, k), weight in counts.items():
            for x, y, z in vectors(n):
                new[i+x, j+y, k+z] += weight
        counts = new
    return counts


def closed_words(norms):
    left, right = sums_of_three(norms[:3]), sums_of_three(norms[3:])
    assigned = sum(count * right.get((-i, -j, -k), 0)
                   for (i, j, k), count in left.items())
    permutations = math.factorial(6) // math.prod(
        math.factorial(n) for n in Counter(norms).values())
    return permutations * assigned


def norm_multisets(ceiling):
    # Every other particle costs at least one, even if momentum conservation is dropped.
    max_norm = ((ceiling - 5*GRID)**2 // GRID**2) - 1
    available = [(n, *root_interval(n+1)) for n in range(max_norm+1) if vectors(n)]

    def descend(start, prefix, lo, hi):
        slots = 6-len(prefix)
        if not slots:
            yield prefix, lo, hi
            return
        for idx in range(start, len(available)):
            n, lower, upper = available[idx]
            if lo + slots*lower > ceiling:
                break
            yield from descend(idx, prefix+(n,), lo+lower, hi+upper)

    yield from descend(0, (), 0, 0)


def isolation(r):
    base_lo, base_hi = root_interval(1+r)
    lo, hi = 6*base_lo, 6*base_hi
    best, source = GRID, None
    for norms, lower, upper in norm_multisets(hi + GRID):
        if norms == (r,)*6:
            continue
        sep = max(lo-upper, lower-hi, 0)
        if sep < best:
            best, source = sep, ["light_norms_without_momentum_constraint", *norms]
    max_norm = (hi+GRID)**2 // (4*GRID**2) - 9
    for n in range(1, max_norm+1):
        if n == 9*r or not vectors(n):
            continue
        lower, upper = root_interval(9+n)
        sep = max(lo-2*upper, 2*lower-hi, 0)
        if sep < best:
            best, source = sep, ["heavy_norm", n]
    assert best > 0
    return {"certified_gap_lower_ticks": best, "nearest_relaxed_competitor": source,
            "half_width_ticks": best//4, "max_total_readout_error_ticks": best//8}


def physical_windows(delta):
    windows = []
    for k in range(3):
        centre = 6*math.sqrt(2) + k*delta
        # Enclose decimal shift and floating calibration by another 10^(-9).
        margin = 1000
        lwin = math.floor((centre-.01)*GRID)
        hwin = math.ceil((centre+.01)*GRID)
        light = []
        for norms, lower, upper in norm_multisets(hwin+margin):
            if upper < lwin-margin or lower > hwin+margin:
                continue
            assert lower > lwin+margin and upper < hwin-margin
            count = closed_words(norms)
            if count:
                light.append({"squared_norms": list(norms), "ordered": count})
        heavy = []
        for n in range(1, (hwin+margin)**2//(4*GRID**2)-9+1):
            if not vectors(n):
                continue
            lower, upper = root_interval(9+n)
            if 2*upper >= lwin-margin and 2*lower <= hwin+margin:
                assert 2*lower > lwin+margin and 2*upper < hwin-margin
                heavy.append(n)
        windows.append({"centre": round(centre, 9), "half_width": .01,
                        "heavy_squared_norms": heavy, "light": light})
    return windows


def calculate():
    original = json.loads((HERE.parent/"../archive_1818_1854/1840/inputs.json").read_text(encoding="utf8"))
    assert original["periodic_box_length_over_2pi"] == 1
    assert original["positive_masses_scalar_dirac"] == [1, 3]
    delta = json.loads((HERE.parent/"../archive_1855_1892/1861/results.json").read_text(encoding="utf8"))["delivered_line"]
    shells = []
    for r in [1, 2]:
        light = closed_words((r,)*6)
        heavy_deg = len(vectors(9*r))
        heavy = heavy_deg*Fraction(2*r, 1+r)
        # Strip coupling and V^-4; multiply by 6!*2^6, common to both light lines.
        kg = Fraction(light, (1+r)**3)
        shells.append({"r": r, "E": round(6*math.sqrt(1+r), 10), "light_ordered": light,
                       "heavy_vector_count": heavy_deg, "heavy_weight": str(heavy),
                       "light_reduced_weight": str(kg), "K_over_H_reduced": str(kg/heavy),
                       **isolation(r)})
    ratio = Fraction(shells[1]["K_over_H_reduced"])/Fraction(shells[0]["K_over_H_reduced"])
    # A common, finite 12-fold box pulse with calibrated centre and a coarse E<=12 veto.
    k_budget = 13**15 / min(float(Fraction(s["light_reduced_weight"])) for s in shells)
    h_budget = 2*11**3 / min(float(Fraction(s["heavy_weight"])) for s in shells)
    target_floor = (math.sin(1/24)/(1/24))**24
    leak = max(k_budget, h_budget) * (24/239)**24 / target_floor
    assert leak < 3e-10
    for shell in shells:
        shell["sufficient_finite_pulse_duration"] = math.ceil(
            Fraction(240*GRID, shell["certified_gap_lower_ticks"]))
    near_heavy = [len(vectors(n))*Fraction(2*n, 9+n) for n in [1, 2]]
    assert near_heavy[0]/sum(near_heavy) == Fraction(11, 51)
    original_one_pattern = Fraction(math.comb(6, 3), shells[0]["light_ordered"])
    assert original_one_pattern == Fraction(1, 93)
    bins = physical_windows(delta)
    assert bins[0]["heavy_squared_norms"] == [9]
    assert not bins[1]["heavy_squared_norms"]
    return {"units": "hbar=c=m_K=1; L=2pi; integer gap ticks = 1e-12",
            "inclusive_resolved_shells": shells, "double_ratio": str(ratio),
            "double_ratio_decimal": round(float(ratio), 10),
            "extra_source_energy_vs_original": round(6*(math.sqrt(3)-math.sqrt(2)), 10),
            "finite_time_Born_veto_6_to_12": {
                "coarse_veto_includes_both_centres": True, "pulse_convolution_order": 12,
                "max_centre_detuning_in_inverse_duration": 1,
                "target_power_floor": round(target_floor, 9),
                "other_lines_to_target_per_species_upper_bound": float(f"{leak:.8g}")},
            "original_x_three_pairs_fraction_with_local_contact": str(original_one_pattern),
            "finite_near_threshold_cumulative_double_ratio": "11/51",
            "heavy_first_open_Q": round(2*math.sqrt(10)-6, 10),
            "light_first_excited_Q": round(2*(math.sqrt(2)-1), 10),
            "original_cube_continuum_protocol_windows": bins,
            "independent_four_yield_relative_errors_1pct_rescale_bounds":
                [round((.99/1.01)**2, 9), round((1.01/.99)**2, 9)]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    result = calculate()
    contents = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    path = HERE/"independent_results.json"
    if args.check:
        if result != json.loads(path.read_text(encoding="utf8")):
            raise SystemExit("Stored independent results differ")
    else:
        path.write_text(contents, encoding="utf8")
    digest = hashlib.sha256(contents.encode()).hexdigest()[:12]
    print(f"{digest} K/H double ratio {result['double_ratio']}, near threshold 11/51")
