"""Two bounded standing-wave outputs and the four choices of endpoint orientation."""
import argparse
import hashlib
import json
import math
from decimal import Decimal as D, getcontext
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "archive_1290_1307" / "1303"
getcontext().prec = 44


def odd_weight(a, n=8192):
    """Monotone radial rectangles times alternating bounds for (1-sinc)/2."""
    a = D(a.numerator)/a.denominator
    lo_n = hi_n = lo_d = hi_d = D(0)
    left, exp_left = D(0), D(-2).exp()
    guard = D("1e-36")
    for i in range(n):
        right = D(i+1)/n
        exp_right = (-2/(1-right**2)).exp() if i+1 < n else D(0)
        density_lo = left**2 * max(D(0), exp_right-guard)
        density_hi = right**2 * (exp_left+guard)
        yl, yr = 2*a*left, 2*a*right
        sinc_lo = yl**2/12 - yl**4/240
        sinc_hi = yr**2/12 - yr**4/240 + yr**6/10080
        lo_d += density_lo
        hi_d += density_hi
        lo_n += density_lo*sinc_lo
        hi_n += density_hi*sinc_hi
        left, exp_left = right, exp_right
    return [float(lo_n/hi_d-guard), float(hi_n/lo_d+guard)]


def central_weight(a):
    x, w = np.polynomial.legendre.leggauss(96)
    r, w = (x+1)/2, w/2
    dens = w*r*r*np.exp(-2/(1-r*r))
    y = 2*float(a)*r
    odd = y*y/12 - y**4/240 + y**6/10080 - y**8/725760 + y**10/79833600
    return float(np.sum(dens*odd)/np.sum(dens))


def majority_error(n, distance):
    assert n % 2 == 1
    k = n//2
    p = (1+distance)/2
    term = math.exp(math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)
                    + k*math.log(p)+(n-k)*math.log1p(-p))
    tail = term
    while k and term > 1e-21:
        term *= (k/(n-k+1)) * ((1-p)/p)
        tail += term
        k -= 1
    return tail


def minimum_odd_majority(distance, epsilon):
    lo, hi = -1, 1
    while majority_error(2*hi+1, distance) > epsilon:
        hi *= 2
    while hi-lo > 1:
        mid = (hi+lo)//2
        if majority_error(2*mid+1, distance) <= epsilon:
            hi = mid
        else:
            lo = mid
    return 2*hi+1


def carrier_test(weight):
    base = np.array([math.sqrt(1-weight), math.sqrt(weight)])
    h = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    measurements = {}
    for sign in (1, -1):
        state = base*np.array([1, 1j*sign])
        # Detune only the odd standing mode, then interfere the two real masks.
        amplitudes = h@np.diag([1, -1j])@state
        measurements[str(sign)] = float(abs(amplitudes[0])**2)
    p0 = np.outer(base*np.array([1, 1j]), base*np.array([1, -1j]))
    p1 = p0.conjugate()
    distance = np.sum(np.abs(np.linalg.eigvalsh(p0-p1)))/2
    assert abs(measurements["1"]-measurements["-1"]-distance) < 1.e-14
    # Rebit model of the material/source coupling, diagonal current and occupations.
    local_J = np.array([[0., 1.], [-1., 0.]])
    reversal = np.diag([1., -1.])
    assert np.array_equal(reversal@local_J@reversal, -local_J)
    assert np.array_equal(np.kron(np.eye(2), reversal)@np.kron(local_J, np.eye(2))@
                          np.kron(np.eye(2), reversal), np.kron(local_J, np.eye(2)))
    return measurements


def integrand_test():
    # Algebraic proof applies pointwise; a few pairs also test odd/even and phase signs.
    u = np.array([[.004, -.007, .014], [-.006, .01, -.009], [.005, .012, -.003]])
    v = np.array([[-.012, .002, .006], [.011, .002, .019], [-.013, -.002, .016]])
    t, center = .47, np.array([0., 0., .25])
    s2 = t*t-np.sum((center+v-u)**2, axis=1)
    assert np.allclose(s2, t*t-np.sum((center-u+v)**2, axis=1))
    residuals = []
    for src, dst in product((1, -1), repeat=2):
        phase = np.exp(1j*(src*u[:, 2]-dst*v[:, 2]))
        swapped = np.exp(1j*(-src*v[:, 2]+dst*u[:, 2]))
        if src != dst:
            residuals.append(float(np.max(np.abs(phase-np.conjugate(swapped)))))
    assert max(residuals) < 1.e-15
    return max(residuals)


def compute():
    old = json.loads((OLD/"results.json").read_text(encoding="utf-8"))
    cert = old["exact_uniform_certificate"]
    a = Fraction(cert["a"])
    interval, point = odd_weight(a), central_weight(a)
    assert interval[0] < point < interval[1] < .5
    distance = 2*math.sqrt(point*(1-point))
    lo, hi = [2*math.sqrt(v*(1-v)) for v in interval]
    # A conservative published count; additional margin covers evaluation of the binary tail.
    n = minimum_odd_majority(lo, .0498)
    overlap_max = 1-2*interval[0]
    overlap_min = 1-2*interval[1]
    helstrom_limit = lambda overlap: math.ceil(math.log(.19)/(2*math.log(overlap)))
    rows = {f"{s},{r}": (s+r)/2 for s, r in product((1, -1), repeat=2)}
    weights = [.1, .35, .05, .5]
    keys = list(product((1, -1), repeat=2))
    marginals = [sum(w*key[i] for w, key in zip(weights, keys)) for i in (0, 1)]
    mixture = sum(w*rows[f"{s},{r}"] for w, (s, r) in zip(weights, keys))
    assert abs(mixture - sum(marginals)/2) < 1e-14
    return {"registered_source": {"a": str(a), "p": 1, "mass_unit": cert["mu"],
             "matched_cycle_lower_bound": cert["cycle_strict_lower_bound"]},
            "bounded_calibrator": {"radial_probability_odd_bounds": interval,
            "odd_probability_quadrature": point, "trace_distance_bounds": [lo, hi],
            "trace_distance": distance, "one_plus_port_probability": carrier_test(point),
            "ideal_equal_prior_single_copy_error": (1-distance)/2,
            "fixed_sign_optimal_collective_copies_to_5pct_enclosure":
            [helstrom_limit(overlap_min), helstrom_limit(overlap_max)],
            "single_port_independent_majority_copies_safe_at_5pct": n,
            "majority_error_at_conservative_D": majority_error(n, lo),
            "sufficient_equal_prior_joint_copies_at_each_end_2p5pct":
            minimum_odd_majority(lo, .0248),
            "max_per_probability_offset_for_disjoint_windows": lo/2,
            "detuning_phase_error_example": .1,
            "port_visibility_lower_at_phase_error": lo*math.cos(.1)},
            "four_terminations_cycle_in_units_of_matched_cycle": rows,
            "opposite_integrand_conjugation_max_error": integrand_test(),
            "correlated_orientation_example": {"weights_pp_pm_mp_mm": weights,
            "two_signed_local_means": marginals, "signed_cycle": mixture}}


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return float(f"{x:.12g}") if isinstance(x, float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = clean(compute())
    out = HERE / "independent_results.json"
    if args.check:
        if json.loads(out.read_text(encoding="utf-8")) != results:
            raise SystemExit("independent check failed")
    else:
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print("1874 independent", hashlib.sha256(json.dumps(results, sort_keys=True).encode()).hexdigest()[:12])
