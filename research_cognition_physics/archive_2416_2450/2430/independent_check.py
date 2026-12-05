"""Four-site signed exchange from a measured two-axis collective spin, with or without a fixed excitation shell."""
import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


def spectral_points(n, q=None):
    norm = math.perm(n, 4)
    points = []
    for twice_j in range(n%2, n+1, 2):
        j = F(twice_j, 2)
        for twice_m in range(-twice_j, twice_j+1, 2):
            m = F(twice_m, 2)
            if q is not None and m+n/F(2) != q:
                continue
            w = j*(j+1)-m*m
            e = w - F(n, 2)
            numerator = e*e-(n-2)*e - (F(n*n, 4)-m*m)
            points.append((w, numerator/norm))
    return sorted(set(points))


def bounds(points, observation):
    values = [r for s,r in points if s == observation]
    for (a,x),(b,y) in itertools.combinations(points,2):
        if a < observation < b:
            values.append(((b-observation)*x + (observation-a)*y)/(b-a))
    return min(values), max(values)


def check_matrices(n, q):
    words = [x for x in range(2**n) if x.bit_count() == q]
    d = len(words)
    first = np.zeros((d,d))
    second = np.zeros((d,d))
    for row,x in enumerate(words):
        for col,y in enumerate(words):
            distance = (x^y).bit_count()
            first[row,col] = (distance == 2)
            second[row,col] = 4*(distance == 4)
    assert np.array_equal(first@first-(n-2)*first-q*(n-q)*np.eye(d), second)
    return words, first, second


def reduced_pair(rho, words, i, j):
    ans = np.zeros((4,4))
    mask = (1<<i) | (1<<j)
    def pair(x):
        return 2*((x>>i)&1) + ((x>>j)&1)
    for a,x in enumerate(words):
        for b,y in enumerate(words):
            if x & ~mask == y & ~mask:
                ans[pair(x), pair(y)] += rho[a,b]
    return ans


def run():
    for n in (4,5,6):
        for q in range(n + 1):
            check_matrices(n,q)
    words, matrix, fourth = check_matrices(6,3)
    eig, vec = np.linalg.eigh(matrix)
    def sector(e):
        selected = vec[:, np.isclose(eig, e)]
        return selected @ selected.T / selected.shape[1]
    rho_low = (sector(3)+sector(9))/2
    rho_high = 0.25*sector(-3)+0.75*sector(9)
    for i,j in itertools.combinations(range(6),2):
        assert np.allclose(reduced_pair(rho_low, words, i, j), reduced_pair(rho_high, words, i, j))
    for rho, target4 in [(rho_low, F(1,30)), (rho_high, F(1,12))]:
        assert abs(np.trace(rho@matrix) - 6) < 1e-13
        assert abs(np.trace(rho@fourth)/360-float(target4)) < 1e-14
    assert bounds(spectral_points(6,3), F(9)) == (F(1,30), F(1,12))
    assert bounds(spectral_points(6,3), F(12)) == (F(1,10), F(1,10))
    records = {}
    for n,value,err in [(5,F("8.08"),F(".04")), (4,F("5.39"),F(".07"))]:
        points = spectral_points(n)
        low, high = bounds(points,value)
        # Include interior hull vertices when profiling the full reported range.
        scans = {value-err, value+err, *(s for s,r in points if value-err <= s <= value+err)}
        spread = [bounds(points, v) for v in scans]
        records[str(n)] = {
            "published_collective_spin_central_and_error": [float(value), float(err)],
            "four_site_lower_upper_at_central": [str(low), str(high)],
            "four_site_lower_upper_at_central_decimal": [float(low), float(high)],
            "union_if_spin_in_quoted_range": [str(min(a for a,b in spread)),
                                             str(max(b for a,b in spread))],
            "require_fixed_q": False,
        }
    remaining = [pt for pt in spectral_points(4) if pt[0] != 6]
    def four_with_fidelity(w, fidelity):
        residual_mean = (w - 6*fidelity) / (1-fidelity)
        low, high = bounds(remaining, residual_mean)
        result = (fidelity/6+(1-fidelity)*low, fidelity/6+(1-fidelity)*high)
        assert result == ((2*fidelity+w-5)/18, (6*fidelity+5-w)/30)
        return result
    joint = four_with_fidelity(F("5.39"), F(".66"))
    corners = [four_with_fidelity(w,f) for w,f in itertools.product(
        [F("5.32"),F("5.46")], [F(".61"),F(".71")])]
    assert joint == (F(".095"), F(".119"))
    records["4"]["independent_fidelity_same_sample"] = {
        "reported_Dicke_fidelity_central_error": [.66,.05],
        "sharp_joint_central": list(map(str,joint)),
        "sharp_joint_quoted_rectangle": [str(min(a for a,b in corners)), str(max(b for a,b in corners))],
    }
    return {
        "observable": "mean over uniformly ordered distinct sites of Re(sigma+ sigma- sigma+ sigma-)",
        "source": "R. Prevedel et al. arXiv:0903.2212v2, projection results for five and four sites",
        "actual_measurement_is_collective_spin_only": True,
        "projected_experimental_samples": records,
        "fixed_six_q3_demo_at_mean_E6": {
            "mean_two_site_ordered_harmonic": "1/5", "mean_collective_spin_W": 9,
            "all_15_pair_states_equal_in_both_models": True, "four_site_interval": ["1/30", "1/12"],
        },
        "fixed_six_q3_maximum_Dicke_four_site": "1/10",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    file = Path(__file__).with_name("independent_results.json")
    data = (json.dumps(run(), ensure_ascii=False, indent=2)+"\n").encode("utf-8")
    if args.check:
        if file.read_bytes() != data:
            raise SystemExit("2430 independent results differ")
    else:
        file.write_bytes(data)
    print("2430 independent", hashlib.sha256(data).hexdigest()[:12])
