"""Opposite gamma tags, window bounds, noise budget and nonparametric inversion."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def integral(power, lo):
    """Integral from lo to one of u**(power-1)."""
    return -math.log(lo) if abs(power) < 1e-12 else -math.expm1(power * math.log(lo)) / power


def calculate():
    config = read(HERE / "independent_inputs.json")
    be = read(HERE / config["beest"])
    bead = read(HERE / config["microsphere"])
    t0, tg = be["source_recoils_eV"]
    amp = 2 * math.sqrt(t0 * tg)
    p_gamma = be["source_excited_gamma_kev"] / 1000
    p0 = p_gamma * math.sqrt(t0 / tg)
    second = 3 * (be["design_second_moment_rms_eV"] / amp) ** 2
    ratio = 2 * second / (1 - second)
    cap = math.cos(math.radians(be["gate_half_angle_deg"]))
    cut = config["fixed_absolute_threshold_over_A"]
    delta = config["design_heat_absolute_error_eV"] / amp
    assert 0 < delta < cut < 1 - delta
    nodes, weights = np.polynomial.legendre.leggauss(96)
    def quadrature(f, a, b):
        return float((b-a)/2 * np.dot(weights, f(a+(nodes+1)*(b-a)/2)))
    def k(cut, rate):
        a = ratio * (1 + rate)
        out = ratio / 2 * (integral(a, cut) - cut ** 2 * integral(a - 2, cut))
        numerical = quadrature(lambda u: ratio * u**(a-1) * (1-(cut/u)**2)/2, cut, 1)
        assert abs(numerical - out) < 1e-12
        return out
    def accepted(cut):
        return ratio*(integral(ratio,cut)-cut*integral(ratio-1,cut))
    rate = be["redirection_rate_per_mean_life"]
    intervals = [[cap*k(cut+delta,lam), k(cut-delta,lam)] for lam in (0,rate)]
    gap = intervals[0][0] - intervals[1][1] - 2*config["odd_systematic_budget_per_candidate"]
    assert gap > 0
    alpha = config["target_single_model_misclassification_probability"]
    budgets = []
    for noise in bead["published_2024"]["best_and_worst_sigma_x_MeV_over_c"]:
        # Conditional variance limit of a zero-mean independent additive error;
        # not a Gaussian single-shot bound, not a transfer of calibration.
        vmax = accepted(cut-delta)*((1+(p_gamma/p0)*(1-cap))**2 + (noise/p0)**2)
        n = 2*math.ceil(2*vmax*(1-alpha)/(alpha*gap**2))
        assert vmax/(vmax+n*(gap/2)**2) <= alpha
        budgets.append({"conditional_noise_sd_MeV_per_c":noise,"even_total_events_sufficient":n})
    # Integrated inversion: recover the weighted mean directional memory
    # without taking derivatives of noisy spectra. Test against direct integration.
    # Probability of |X|>d and the signed first-moment density are insensitive
    # to arbitrary invertible reparameterization of the stopping time.
    u1, u2 = config["finite_speed_bands"]
    def speed_weighted_memory(lam):
        def H(d): return ratio * integral(ratio*(1+lam)-2, d)
        def F(d): return ratio * integral(ratio-1,d)
        num = H(u1)-H(u2)
        den = F(u1)-F(u2)
        result = num/den  # weighted mean of m(u)/u, not m(u)
        qa = quadrature(lambda u:ratio*u**(ratio*(1+lam)-3),u1,u2)
        qb = quadrature(lambda u:ratio*u**(ratio-2),u1,u2)
        assert abs(result-qa/qb)<1e-11
        return result
    return {"optical_tagged_momentum_unit_MeV_per_c":round(p0,7),
            "window_eV_each_side_of_center":round(amp*cut,6),
            "intrinsic_kept_fraction":round(accepted(cut),7),
            "classification_ranges_straight_then_four_resets_per_lifetime":
                 [[round(x,7) for x in pair] for pair in intervals],
            "post_systematic_separation":round(gap,7),
            "mechanical_contrast_after_systematics_MeV_per_c":round(p0*gap,7),
            "conditional_sufficient_counts_before_heat_cut":budgets,
            "band_mean_of_memory_over_speed_weighted_by_h_over_u":
                [round(speed_weighted_memory(lam),7) for lam in (0,rate)]}

if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=calculate()
    dest=HERE/"independent_results.json"
    if args.check:
        assert out == read(dest)
    else:
        with dest.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(out,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(out,ensure_ascii=False))
