"""Recoil-only timelike-source check and reproducible CENNS-10 data extraction."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
PREFIX = "cenns10datarelease2020/Data/"


def release_summary(filename):
    with ZipFile(filename) as archive:
        def rows(name, header=0):
            lines = archive.read(PREFIX + name).decode("ascii").splitlines()[header:]
            return [list(map(float, line.split())) for line in lines if line.strip()]

        on = rows("datanobkgsub.txt")
        assert len(on) == 12 * 8 * 10 and len({tuple(row[:3]) for row in on}) == len(on)
        counts = [sum(int(n) for energy, _, _, n in on if energy == center)
                  for center in range(5, 116, 10)]
        assert all(n.is_integer() for *_, n in on) and sum(counts) == 3752
        eff = rows("CENNS10AnlAEfficiency.txt")
        energy = rows("OneDProjections/energydata1d.txt", 1)
        return {"zip_sha256": hashlib.sha256(Path(filename).read_bytes()).hexdigest(),
                "on_beam_by_10_keVee": counts, "fit_projection_15_25": energy[1:3],
                "eff_efficiency_midpoints_10_to_30": [r[2] for r in eff if 10 < r[0] < 30],
                "eff_reconstructed_anchors": [r for r in eff if r[0] in (2.25, 5.25)]}


def times(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, value in enumerate(a):
        for j, multiplier in enumerate(b):
            out[i+j] += value * multiplier
    return out


def evaluate(coefficients, x):
    return sum(v * x**i for i, v in enumerate(coefficients))


def derivative(coefficients):
    return [i * value for i, value in enumerate(coefficients) if i]


def bisect(f, lo, hi):
    flo = f(lo)
    assert flo * f(hi) < 0
    for _ in range(80):
        mid = (hi + lo) / 2
        if flo * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (hi + lo) / 2


def recoil_curve(u, e0, mass, exact):
    # t = minimum neutrino energy / E0, and recoil in keV.
    eps = 2 * e0 / mass if exact else Fraction(0)
    num = [2, 2*eps, -10 - Fraction(11, 3)*eps, 12, -4+3*eps, -Fraction(4, 3)*eps]
    den = [1, eps, -1/u**2-eps/u]
    first, second = times(derivative(num), den), times(num, derivative(den))
    h = [a - b for a, b in zip(first, second)]
    assert h[0] == 0
    h = h[1:]
    while h[-1] == 0:
        h.pop()
    # Descartes under t=u*z/(1+z) certifies the root count in (0,u) exactly.
    degree = len(h)-1
    transformed = [sum(h[i] * u**i * math.comb(degree-i, j-i) for i in range(j+1))
                   for j in range(degree+1)]
    signs = [1 if v > 0 else -1 for v in transformed if v]
    assert sum(x != y for x,y in zip(signs,signs[1:])) == 1 and signs[0] == -1
    uf, ef, mf, epsf = map(float, (u, e0, mass, eps))
    hn, nn, dd = [list(map(float, p)) for p in (h, num, den)]
    turn = bisect(lambda t: evaluate(hn, t), 0, uf)
    def energy(t):
        return 2000 * ef**2 * t*t / (mf*(1 + epsf*t))
    def ratio(t):
        return evaluate(nn, t) / evaluate(dd, t)
    def at_kev(T):
        b = T / 1000
        t = (b+math.sqrt(b*b+2*mf*b))/(2*ef) if exact else math.sqrt(mf*b/2)/ef
        return ratio(t)
    def r10(y):
        return round(y, 9)
    return {"prompt_endpoint_keVnr":r10(energy(uf)), "turn_keVnr":r10(energy(turn)),
            "minimum_ratio":r10(ratio(turn)), "descartes_signs":signs,
            "two_keVnr_values_for_ratio_1p95":
                [r10(energy(bisect(lambda x: ratio(x)-1.95, a, b)))
                 for a,b in [(0,turn),(turn,uf*(1-1e-10))]],
            "ratio_at_20_25_30_35_40": [r10(at_kev(T)) for T in (20,25,30,35,40)]}


def leakage(endpoint, a, b, resolution, efficiency):
    # Independent-window Gaussian probability at the brightest kinematically allowed recoil.
    mean = (a + b*endpoint)*endpoint
    sigma = resolution * math.sqrt(mean)
    def tail(y):
        return math.erfc((y - mean)/(math.sqrt(2)*sigma)) / 2
    accepted = [weight * (tail(10+i/2) - tail(10+(i+1)/2))
                for i,weight in enumerate(efficiency)]
    return {"max_true_mean_keVee":round(mean,8), "sigma_keVee":round(sigma,8),
            "window_ratio_upper":round(sum(accepted[20:])/sum(accepted[:20]),10)}


def run(inp):
    pi, mu, M = map(Fraction, inp["nominal_pi_mu_Ar40_MeV"])
    e0 = mu/2
    ep = (pi*pi-mu*mu)/(2*pi)
    results = {name:recoil_curve(ep/e0, e0, M, exact)
               for name, exact in [("leading",False),("elastic_spin_zero",True)]}
    snap = inp["source_projection"]
    a,b = inp["QF_a_b"]
    for tag, mass in [("Ar40",float(M)), ("all_stable_Ar_mass_floor",inp["safe_nuclear_mass_floor_MeV"])]:
        endpoint = 2000 * float(ep)**2 / (mass+2*float(ep))
        results[tag] = leakage(endpoint, a,b, inp["resolution"], snap["eff_efficiency_midpoints_10_to_30"])
    results["all_stable_Ar_QF_rectangular_upper_corner"] = leakage(
        endpoint, a+0.006, b+0.00009, inp["resolution"], snap["eff_efficiency_midpoints_10_to_30"])
    # A finite counterexample: at the accessible true recoil 46 keV, replace a
    # Gaussian by two light outputs with exactly the same calibrated mean/variance.
    true_nr = 46
    mean = true_nr*(a+b*true_nr)
    var = inp["resolution"]**2 * mean
    high = 20.25
    low = mean-var/(high-mean)
    prob = var/(var+(high-mean)**2)
    assert 10 < low < 20 and abs((1-prob)*low+prob*high-mean) < 1e-10
    efficiency = snap["eff_efficiency_midpoints_10_to_30"]
    results["equal_variance_two_point_response_at_46_keVnr"] = {
        "low_keVee":round(low,8), "high_keVee":high, "upper_probability":round(prob,8),
        "accepted_upper_to_middle":round(prob*efficiency[20]/((1-prob)*efficiency[int(2*(low-10))]),8)}
    eta = results["all_stable_Ar_mass_floor"]["window_ratio_upper"]
    lo,hi = snap["fit_projection_15_25"]
    expected = hi[3] - eta*lo[3]
    residual = (hi[1]-hi[4]) - eta*(lo[1]-lo[4])
    results["published_bins"] = {
        "on_10to20_20to30":snap["on_beam_by_10_keVee"][1:3],
        "fitted_total_CEvNS_upper_minus_bound_times_lower":round(expected,7),
        "data_minus_published_BRN_contrast":round(residual,7),
        "counting_scale_if_disjoint_bins_independent_and_background_prediction_fixed":
            round(math.hypot(hi[2], eta*lo[2]),7)}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify-source", type=Path, help="optional original collaboration ZIP")
    args = parser.parse_args()
    inp = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    if args.verify_source:
        assert release_summary(args.verify_source) == inp["source_projection"]
    result = run(inp)
    data = (json.dumps(result,indent=2) + "\n").encode()
    out = HERE/"results.json"
    if args.check:
        assert json.loads(out.read_text(encoding="utf8")) == result
    else:
        out.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
