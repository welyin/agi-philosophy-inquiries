"""KLOE Table 4. Leading massive-electron point radiation and a shape-only norm bound."""
from pathlib import Path
import argparse
from functools import lru_cache
import hashlib
import json
import math

from numpy.polynomial.legendre import leggauss


MK, ME, MMU = 493.677, 0.51099895, 105.6583755  # MeV
ALPHA = 1 / 137.035999177
R = (ME / MK)**2
CUT = 2 * math.hypot(200, ME) / MK - R
EDGES = [10, 50, 100, 150, 200, 250]
DATA = [0.94, 2.03, 4.47, 4.81, 2.58]
STAT = [0.30, 0.22, 0.30, 0.37, 0.26]
SYST = [0.03, 0.02, 0.03, 0.04, 0.03]
PREF = 1e6 * ALPHA / (2*math.pi) * (ME/MMU)**2 / (1-(MMU/MK)**2)**2
OUT = Path(__file__).with_name("independent_results.json")


@lru_cache(None)
def nodes(order):
    return list(zip(*[v.tolist() for v in leggauss(order)]))


def quad(func, lo, hi, order):
    mid, half = (lo+hi)/2, (hi-lo)/2
    return half * math.fsum(w*func(mid+half*j) for j, w in nodes(order))


def electron_integral(x, direct):
    zmin = max(x + CUT - 1, x*R/(1-x))
    width = math.log(x/zmin)
    a = x*x + 2*(1-x)*(1-R)
    b = 2*x*R*(1-R)
    if direct:
        def integrand(u):
            z = zmin * math.exp(u)
            return (x-z)*(a-b/z)/(x*x)
        return quad(integrand, 0, width, 32)
    return ((x*a+b)*width + a*x*math.expm1(-width) - b*math.expm1(width))/(x*x)


def point_bins(order, direct=False):
    v = 2 - CUT - R
    disc = math.sqrt(v*v - 4*(1-CUT))
    switches = [(v-disc)/2, (v+disc)/2]
    # Logarithmic neighborhoods resolve both collinear endpoints of the momentum cut.
    knots = {s+d for s in switches for scale in (0, R/10, R, 10*R, 100*R, .001, .01, .1)
             for d in (-scale, scale)}
    rates = []
    for elow, ehigh in zip(EDGES, EDGES[1:]):
        lo, hi = 2*elow/MK, min(2*ehigh/MK, 1-R)
        sub = sorted({lo, hi} | {p for p in knots if lo < p < hi})
        rates.append(PREF * math.fsum(quad(lambda x: electron_integral(x, direct),
                                          l, h, order) for l, h in zip(sub, sub[1:])))
    return rates


def profile(points, low, high):
    """Nearest allowed norm vector to the ray c sqrt(B), c>=0. All bin phases free."""
    low, high = [list(map(math.sqrt, v)) for v in (low, high)]
    b = list(map(math.sqrt, points))
    def amplitudes(c):
        return [max(l, min(h, c*x)) for l, h, x in zip(low, high, b)]
    lo, hi = 0., max(h/x for h, x in zip(high, b))
    for _ in range(100):
        c = (lo+hi)/2
        derivative = sum(x*(c*x-y) for x, y in zip(b, amplitudes(c)))
        if derivative < 0:
            lo = c
        else:
            hi = c
    c = (lo+hi)/2
    a = amplitudes(c)
    return {"common_amplitude_scale": c, "rates_at_minimum": [v*v for v in a],
            "minimum_residual_norm_squared": sum((v-c*x)**2 for v, x in zip(a, b))}


def cleaned(v):
    if isinstance(v, float):
        return float(format(v, ".10g"))
    if isinstance(v, list):
        return list(map(cleaned, v))
    if isinstance(v, dict):
        return {k: cleaned(w) for k, w in v.items()}
    return v


def run():
    point = point_bins(64)
    direct = point_bins(40, True)
    assert max(abs(x-y) for x, y in zip(point, direct)) < 2e-10
    budget = [s+t for s, t in zip(STAT, SYST)]
    lo, hi = [[r+sign*d for r, d in zip(DATA, budget)] for sign in (-1, 1)]
    hard = [(math.sqrt(d)-math.sqrt(b))**2 for d, b in zip(DATA, point)]
    fixed = [max(0, math.sqrt(l)-math.sqrt(b), math.sqrt(b)-math.sqrt(h))**2
             for l, h, b in zip(lo, hi, point)]
    mid_profile, box_profile = profile(point, DATA, DATA), profile(point, lo, hi)
    exact = sum(DATA) - sum(math.sqrt(r*b) for r,b in zip(DATA, point))**2/sum(point)
    assert abs(mid_profile["minimum_residual_norm_squared"]-exact)<1e-12
    assert sum(fixed)>=box_profile["minimum_residual_norm_squared"]
    return cleaned({"unit": "1e-6 Gamma(K_mu2), O(alpha) with Born muon rate",
                    "kaon_mass_MeV": MK, "electron_mass_MeV": ME, "muon_mass_MeV": MMU,
                    "alpha_inverse": 1/ALPHA, "p_e_cut_MeV": 200,
                    "photon_endpoint_MeV": MK*(1-R)/2, "published_edges_MeV": EDGES,
                    "table4": DATA, "stat": STAT, "syst": SYST, "box_low": lo, "box_high": hi,
                    "point": point, "point_sum": sum(point),
                    "point_only_bin1_to_bin5_marginal_box_prediction":
                        [lo[0]*point[-1]/point[0], hi[0]*point[-1]/point[0]],
                    "bin5_lower_over_point_prediction_upper":lo[-1]*point[0]/(hi[0]*point[-1]),
                    "fixed_point_residual_lower_at_central_values": hard,
                    "fixed_point_residual_lower_at_box": fixed,
                    "fixed_point_residual_fraction_lower_at_central": [h/r for h,r in zip(hard,DATA)],
                    "profile_common_scale_central": mid_profile,"profile_common_scale_box": box_profile,
                    "residual_fraction_box_conservative": box_profile["minimum_residual_norm_squared"]/sum(hi),
                    "absolute_integration_agreement_requirement": 2e-10})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    encoded = (json.dumps(run(), ensure_ascii=False, indent=2)+"\n").encode()
    if args.check:
        assert OUT.read_bytes().replace(b"\r\n", b"\n") == encoded
    else:
        OUT.write_bytes(encoded)
    print("1978 independent", hashlib.sha256(encoded).hexdigest()[:12])
