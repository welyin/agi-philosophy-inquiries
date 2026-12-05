"""Exact integrals and a positive analytic counterexample for the KLOE photon bins."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from math import comb, hypot
from pathlib import Path

HERE = Path(__file__).resolve().parent


def moment(a, b, u, degree, helicity):
    """Integral of x^degree times projected DE weight; electron mass is set to zero."""
    def integrate(lo, hi, terms):
        def power(k):
            return (hi**(k+1) - lo**(k+1)) / (k+1)
        return sum(c*(power(i+degree)-power(i+degree+1)) for i,c in terms) / 3

    total = F(0)
    if a < u:
        total += integrate(a, min(b, u), [(3, 1)])
    if b > u:
        terms = [(0,u**3)]
        if helicity == "plus":
            terms += [(1,-3*u**2), (2,3*u)]
        total += integrate(max(a, u), b, terms)
    return total


def solve_exact(rows):
    """Rows hold five moments and the right side for the monic null polynomial."""
    for i in range(len(rows)):
        pivot = next(k for k in range(i,len(rows)) if rows[k][i])
        rows[i], rows[pivot] = rows[pivot], rows[i]
        scale = rows[i][i]
        rows[i] = [v/scale for v in rows[i]]
        for k in range(len(rows)):
            if k != i:
                gain = rows[k][i]
                rows[k] = [a-gain*b for a,b in zip(rows[k], rows[i])]
    return [row[-1] for row in rows]


def rounded(v):
    return round(float(v), 11)


def calculate(d):
    mass = F(d["charged_kaon_mass_MeV"])
    u = 1 - 2*d["electron_momentum_min_MeV"]/mass
    # Include the soft window only to protect its physical integrated DE rate.
    edges = [min(F(1), 2*F(e)/mass) for e in [0] + d["energy_edges_MeV"]]
    intervals = list(zip(edges, edges[1:]))
    weights = {h: [moment(a,b,u,0,h) for a,b in intervals] for h in ("plus","minus")}
    assert weights["plus"][0] == weights["minus"][0]
    assert all(w>0 for arr in weights.values() for w in arr)
    measurements, stat, sys = (d[key] for key in ("bins_in_1e_minus_6","stat","sys"))
    i, j = d["training_bin_one_based"], d["holdout_bin_one_based"]
    train, holdout = measurements[i-1], measurements[j-1]
    rem = d["illustrative_absolute_remainder_each_hard_bin_in_1e_minus_6"]
    def transfer(w):
        ratio = float(w[j]/w[i])
        residual = holdout - ratio*train
        sigstat, sigsys = (e[j-1]+ratio*e[i-1] for e in (stat,sys))
        return {"ratio": rounded(ratio), "holdout_prediction": rounded(ratio*train),
                "observed_minus_prediction": rounded(residual),
                "propagated_training_stat_sys": [rounded(ratio*e[i-1]) for e in (stat,sys)],
                "max_sd_any_cross_bin_correlations_stat_sys_orthogonal": rounded(hypot(sigstat,sigsys)),
                "max_sd_without_assuming_stat_sys_orthogonal": rounded(sigstat+sigsys),
                "max_bias_if_each_remainder_bounded": rounded((1+ratio)*rem)}
    tests = {h: transfer(w) for h,w in weights.items()}
    obs_ratio = holdout/train
    low, high = tests["minus"]["ratio"], tests["plus"]["ratio"]
    assert low < high
    # For arbitrary constant helicity coefficients, ratio is convex in the positive share.
    fraction = (obs_ratio-low)/(high-low)
    mix_limits = []
    for width in (1, 2):
        # External additive remainders may have either sign in each of the two bins.
        num = holdout - width*(stat[j-1]+sys[j-1]) - rem
        den = train + width*(stat[i-1]+sys[i-1]) + rem
        lower = max(0.0, (num/den - low)/(high-low))
        mix_limits.append({"each_marginal_stat_and_sys_width": width,
                           "min_plus_share_in_DE_training_rate": rounded(lower)})
    soft_and_training = intervals[:j]
    matrix = [[moment(a,b,u,k,"plus") for k in range(len(soft_and_training)+1)]
              for a,b in soft_and_training]
    degree = len(matrix)
    coefficients = solve_exact([row[:-1]+[-row[-1]] for row in matrix]) + [F(1)]
    for row in matrix:
        assert sum(a*b for a,b in zip(row, coefficients)) == 0
    bernstein = [sum(coefficients[k]*F(comb(i,k),comb(degree,k))
                     for k in range(i+1)) for i in range(degree+1)]
    bound = max(abs(v) for v in bernstein)
    assert bound > 0
    normalized = [q/bound for q in coefficients]
    gain = F(d["analytic_squared_form_factor_variation"])
    assert 0 < gain < 1
    a,b = intervals[j]
    mean_poly = sum(q*moment(a,b,u,k,"plus") for k,q in enumerate(normalized))/weights["plus"][j]
    assert mean_poly > 0
    plus_base = train * float(weights["plus"][j]/weights["plus"][i])
    competing = [plus_base*float(1+sign*gain*mean_poly) for sign in (-1,1)]
    r10, rk = d["R10_in_1e_minus_5"][0], d["R_K_in_1e_minus_5"][0]
    soft_deduction = r10/d["acceptance_IB_below_10"][0]
    assert abs(soft_deduction-rk)<0.001
    return {"units_for_rates":"1e-6 per inclusive K_mu2 unless marked",
            "massless_y_cut":rounded(1-u),
            "massless_photon_endpoint_MeV":rounded(mass/2),
            "R_K_from_R10_in_1e_minus_5":rounded(soft_deduction),
            "bin_weights_including_soft_zero_to_ten":{h:list(map(rounded,w)) for h,w in weights.items()},
            "training_data":train, "unfitted_final_bin":holdout, "transfer":tests,
            "constant_helicity_mixture_ratio_interval":[low,high],
            "measured_ratio_central":rounded(obs_ratio),
            "plus_share_in_training_from_two_central_values_only":rounded(fraction),
            "lower_plus_shares_assuming_constant_amplitudes_and_remainder_cap":mix_limits,
            "analytic_counterexample":{"protected_energy_intervals_MeV":[[0,10],[10,50],[50,100],[100,150],[150,200]],
                 "normalized_P_power_coefficients":list(map(rounded,normalized)),
                 "normalized_P_Bernstein_coefficients":list(map(rounded,[q/bound for q in bernstein])),
                 "heldout_average_P":rounded(mean_poly),
                 "rates_at_opposite_deformations":list(map(rounded,competing)),
                 "max_abs_P_proved_by_Bernstein":1,
                 "exact_weighted_integral_zero_in_every_protected_interval":True}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    result = calculate(json.loads((HERE/"inputs.json").read_bytes()))
    body = json.dumps(result, sort_keys=True, indent=2)+"\n"
    path = HERE/"results.json"
    if cli.parse_args().check:
        if json.loads(path.read_bytes()) != result:
            raise SystemExit("Stored results differ")
    else:
        path.write_text(body, encoding="utf-8")
    print("1978 verified", sha256(body.encode()).hexdigest()[:12])
