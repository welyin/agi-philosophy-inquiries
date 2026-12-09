"""Positive three-pion spectra: optimized Euclidean transfer and OPAL window."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


OUT = Path(__file__).with_name("independent_results.json")
ALPHA = 1 / 137.035999177
MASS = .1056583755
LOW, MID, HIGH = .62**2, 1.1**2, 1.8**2


def analyze(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    x = (1 + nodes) / 2
    u = MASS**2*x**2/(1-x)
    w = weights/2 * MASS**2*x**2

    def kernel(s):
        return sum(w / (s+u))

    def critical_q(s):
        measure = w / (s+u)**2
        return (measure @ u) / sum(measure)

    kl, kh = kernel(LOW), kernel(HIGH)
    q = (HIGH*kh-LOW*kl)/(kl-kh)
    lo, hi = LOW, HIGH
    for _ in range(75):
        mid = (lo + hi) / 2
        if critical_q(mid) < q:
            lo = mid
        else:
            hi = mid
    stationary = (lo + hi) / 2

    def ratio(s):
        return math.pi/ALPHA * q / ((s+q)*kernel(s))

    def opal(s):
        a, b = 1.81, 6.07
        return math.pi/ALPHA * (b-a)*s/((s+a)*(s+b)*kernel(s))

    assert LOW < stationary < HIGH
    assert abs(ratio(LOW)-ratio(HIGH))/ratio(LOW) < 2e-14
    min_r, max_r = ratio(LOW), ratio(stationary)
    assert all(min_r*(1-1e-12) <= ratio(s) <= max_r*(1+1e-12)
               for s in np.linspace(LOW, HIGH, 71))
    # BABAR Table VI gives measured components 42.91 and 2.95; subtract only
    # their measured 1.8--2.0 component. These are printed pre-rounded numbers.
    bab_low, bab_high = 42.91, 2.95-.116
    babar = bab_low + bab_high
    below = .0057   # below .62 as estimated by the collaboration, in 1e-10
    from_total = 45.86-.116-below
    belle = 48.91
    def euro(a):
        return [a*1e-10*min_r, a*1e-10*max_r]

    split_opal = [(bab_low*opal(LOW)+bab_high*opal(MID))*1e-10,
                  (bab_low*opal(MID)+bab_high*opal(HIGH))*1e-10]
    assert all(a <= b for a, b in zip([opal(LOW),opal(MID)], [opal(MID),opal(HIGH)]))
    ub_babar = math.hypot(.14, .58) + math.hypot(.005,.013)
    eb_belle = math.hypot(.23,1.07)
    return {"equal_endpoint_q2_GeV2": q, "interior_stationary_s_GeV2": stationary,
            "min_max_delta_alpha_per_a_mu": [min_r, max_r],
            "relative_transfer_span": max_r/min_r-1,
            "common_window_a_mu_1e10_BABAR_sum_and_total_route": [babar, from_total],
            "belle_II_a_mu_1e10": belle, "BABAR_and_Belle_widths_1e10": [ub_babar, eb_belle],
            "delta_alpha_at_chosen_q_BABAR_center_shape": euro(babar),
            "delta_alpha_at_chosen_q_BelleII_center_shape": euro(belle),
            "BABAR_upper_one_width_with_rounding": euro(babar + ub_babar + .015)[1],
            "BelleII_lower_one_width": euro(belle - eb_belle)[0],
            "OPAL_delta_alpha_partial_BABAR_split_center": split_opal,
            "OPAL_delta_alpha_partial_BABAR_unsplit_center":
                [babar*opal(LOW)*1e-10, babar*opal(HIGH)*1e-10],
            "fraction_of_OPAL_hadronic_central_split": [p/(237e-5) for p in split_opal]}


def rounded(item):
    if isinstance(item, dict):
        return {k: rounded(v) for k,v in item.items()}
    if isinstance(item, list):
        return [rounded(v) for v in item]
    return float(f"{item:.9g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    expected = rounded(analyze(128))
    assert expected == rounded(analyze(192))
    if parser.parse_args().check:
        assert expected == json.loads(OUT.read_text(encoding="utf-8"))
        print("3196 independent three-pion check passed")
    else:
        OUT.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
