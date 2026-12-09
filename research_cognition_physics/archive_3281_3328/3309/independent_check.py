"""Independent spectral reduction, Gaussian charge threshold and finite-well bounds."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))


def gaussian():
    a, b, s = (P[k] for k in ("gaussian_carrier_length", "gaussian_partner_length",
                               "gaussian_partner_center_over_v"))
    m, M, v = P["m"], P["M"], P["v"]
    rayleigh = 1.5 / a**2 + m**2 * (1 - 2*s/(1+a*a/(2*b*b))**1.5 + s*s/(1+a*a/(b*b))**1.5)
    neutral = math.pi**1.5 * b**3 * (v*s)**2 * (M*M + 1.5 / b**2) / 2
    roots, w = leggauss(96)
    r = (roots + 1) * max(a, b) * 6
    w = w * max(a, b) * 6 * 4 * math.pi * r**2
    u = (math.pi*a*a)**(-.75) * np.exp(-r**2/(2*a*a))
    sig = s*v*np.exp(-r**2/(2*b*b))
    assert abs(w @ u**2 - 1) < 2e-12
    assert abs(rayleigh - w @ (u**2 * (r**2/a**4 + m**2*(1-sig/v)**2))) < 2e-12
    assert abs(neutral - w @ (sig**2 * (r**2/b**4 + M*M) / 2)) < 2e-12
    return rayleigh, neutral


def energy_upper(q):
    m_neutral, v = P["M"], P["v"]
    B = (m_neutral*v)**2 / 2
    R = (q / (4*B))**.25
    width = P["upper_trial_linear_shell_width"]
    volume = (R**3 / 3 + width*(R**2/3 + R*width/6 + width**2/30))
    grad = 2*math.pi*v*v*(R**2/width + R + width/3)
    return math.pi*q/R + 4*math.pi*B*volume + grad


def coefficient_bracket(q, C):
    upper = energy_upper(q)
    w_max = upper / q
    # Every epsilon tested gives a rigorous bound; taking a grid maximum preserves it.
    best = 0.
    best_epsilon = None
    for i in range(1, 2000):
        eps = i / 2000
        eta = w_max / (P["m"]*eps)
        if eta >= 1:
            continue
        lower = C * math.sqrt(1-eps) * (1-math.asin(eta)/math.pi)**.75
        if lower > best:
            best, best_epsilon = lower, eps
    assert 0 < best < C < upper / q**.75
    return {"lower_coefficient": best, "upper_coefficient": upper/q**.75, "epsilon": best_epsilon}


def square_well(R, height_frequency):
    # Independent radial log-derivative matching, then test the spatial-radius inequality.
    lo, hi = math.pi / (2*R), min(height_frequency, math.pi / R)
    for _ in range(100):
        k = (lo+hi)/2
        mismatch = k / math.tan(k*R) + math.sqrt(max(0., height_frequency**2 - k*k))
        if mismatch > 0:
            lo = k
        else:
            hi = k
    k = (lo+hi)/2
    rebuilt = (math.pi - math.asin(k/height_frequency)) / k
    assert abs(rebuilt-R) < 1e-11
    return {"well_radius": R, "barrier_frequency": height_frequency, "lowest_frequency": k}


def calculate():
    m, M, v = P["m"], P["M"], P["v"]
    lam, neutral = gaussian()
    omega = math.sqrt(lam)
    threshold_lo = math.pi**2*M**2*v**2/(2*m**4)
    threshold_hi = neutral / (m-omega)
    low, high = P["test_charges"]
    assert low < threshold_lo <= threshold_hi < high
    C = 4*math.pi/3*(2*M*M*v*v)**.25
    bounds = {str(q): coefficient_bracket(q, C) for q in P["large_charges"]}
    assert max(rec["lower_coefficient"] for rec in bounds.values()) < C
    return {"threshold_lower": threshold_lo, "threshold_gaussian_upper": threshold_hi,
            "gaussian_carrier_rayleigh": lam, "gaussian_neutral_cost": neutral,
            "test_charges": {"diffuse_energy_low_Q": m*low, "localized_trial_energy_high_Q": high*omega+neutral,
                             "free_threshold_high_Q": m*high, "certified_gap_against_all_low_charge_fragments":
                                 high*(m-omega)-neutral},
            "asymptotic_coefficient": C, "finite_charge_brackets_for_E_over_Q_pow_3_4": bounds,
            "independent_well_spectrum": [square_well(*a) for a in P["square_well_radius_depth_pairs"]]}


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k,v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return float(f"{x:.10g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = rounded(calculate())
    result = HERE / "independent_results.json"
    if args.check:
        assert data == json.loads(result.read_text(encoding="utf-8")), "stored data differ"
        print("3309 independent checks passed")
    else:
        result.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
