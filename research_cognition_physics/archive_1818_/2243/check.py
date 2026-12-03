"""Recompute same-charge classification and photon-yield holdouts from printed values."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def gauss_cdf(x):
    return (1 + math.erf(x / math.sqrt(2))) / 2


def without_shape(d, sigma):
    if d == 0:
        return .5, None
    m = d / 2
    L = (m*m + sigma*sigma) / m
    tv = m / L
    def guess_plus(x):
        return (1 + max(-1, min(1, 2*x/L))) / 2

    for sign in (-1, 1):
        assert math.isclose(tv*sign*L, sign*m)
        assert math.isclose(tv*(1-tv)*L*L, sigma*sigma)
        correct = tv*abs(guess_plus(sign*L) - (sign < 0)) + (1-tv)/2
        assert math.isclose(correct, (1+tv)/2)
    for i in range(-200,201):
        y = i/40
        score = 2*guess_plus(y*L)-1
        assert 2*y-y*y-1e-14 <= score <= 2*y+y*y+1e-14
    return (1+tv)/2, L


def exp_corrected_bin(mean, response):
    term = 1.
    z = response(0)
    for n in range(1,45):
        term *= mean/n
        z += term*response(n)
    return z


def calculate():
    data = CFG["source"]["SLAC"]
    c, c_lo, c_hi = data["collected_photon_eV"]
    s, s_lo, s_hi = data["resolution_eV"]
    ranges = [(c,s),(c-c_lo,s+s_hi),(c+c_hi,s-s_lo)]
    gaussian = [gauss_cdf(d/(2*sigma)) for d,sigma in ranges]
    moments = [without_shape(d,sigma)[0] for d,sigma in ranges]
    design = CFG["designed_test"]
    h = design["h"]
    settings = design["settings_as_multiples_of_h"]
    assert settings == [0,1,2,3]
    assert without_shape(0,s) == (.5,None)
    w = [math.exp(-3*h), -3*math.exp(-2*h), 3*math.exp(-h)]
    tail = (-math.expm1(-h))**3
    y1_extra = (math.exp(2*h)-4*math.exp(h)+3+2*h)/(2*h)
    y2_extra = math.expm1(h)**2/h**2-1
    # Directly sum nonnegative third-difference weights. The tail is attained
    # when every conditional response for n>=3 is one.
    sums = []
    for response in (lambda n:float(n>=3),lambda n:float(n in (1,2)),
                     lambda n:((17*n+9)%23)/22):
        z = [exp_corrected_bin(j*h,response) for j in settings]
        p = [x*math.exp(-j*h) for j,x in enumerate(z)]
        a1 = (-3*z[0]+4*z[1]-z[2])/(2*h)
        a2 = (z[2]-2*z[1]+z[0])/h**2
        assert a1-1e-12 <= response(1) <= a1+y1_extra+1e-12
        assert a2-y2_extra-1e-12 <= response(2) <= a2+1e-12
        gap = p[3]-sum(coef*value for coef,value in zip(w,p))
        assert -1e-13 <= gap <= tail+1e-13
        sums.append(gap)
    assert math.isclose(sums[0],tail,abs_tol=1e-14) and abs(sums[1]) < 1e-14
    # The two binary-port instruments have identical complete calibration
    # histograms at three lamp settings and different ones at the fourth.
    q = Fraction(str(h))
    t = Fraction(design["countermodel_t"]).limit_denominator()
    changes = (0, 2*q*q*t, -6*q*t, 6*t)
    baseline = Fraction(design["countermodel_baseline_bin_probability"])
    def model(sign, n):
        return float(baseline+sign*changes[n]) if n<len(changes) else float(baseline)
    alt = []
    for sign in [-1,1]:
        assert all(0 <= model(sign,n) <= 1 for n in range(5))
        alt.append([math.exp(-j*h)*exp_corrected_bin(j*h,lambda n:model(sign,n))
                    for j in range(4)])
    assert all(abs(a-b)<1e-14 for a,b in zip(alt[0][:3],alt[1][:3]))
    raw_difference = alt[1][3]-alt[0][3]
    assert math.isclose(raw_difference,12*float(t)*h**3*math.exp(-3*h))
    l1 = 1+sum(abs(n) for n in w)
    shots = math.ceil(math.log(8/design["familywise_error"])*l1*l1/(2*tail*tail))
    # Direct channel models: loss per photon and loss per pair have identical
    # centers on the one-pair-per-photon diagonal, at every voltage.
    photon = data["photon_eV"]
    loss = data["loss_eV"][0]
    pairs = design["same_true_transported_pairs"]
    classes = [(1,pairs),(2,pairs)]
    photon_loss_model = [n*c for n,e in classes]
    pair_loss_model = [n*photon-e*loss for n,e in classes]
    assert all(math.isclose(n*c, n*(photon-loss)) for n in range(8))
    assert math.isclose(photon_loss_model[1]-photon_loss_model[0],c)
    assert math.isclose(pair_loss_model[1]-pair_loss_model[0],photon)
    def rounded(seq):
        return [round(x,10) for x in seq]
    return {
        "round":2243,"same_two_full_pairs": {
            "class_order_as_photons_then_pairs": classes,
            "phonon_centers_above_bias_work_loss_per_photon_eV":rounded(photon_loss_model),
            "alternative_loss_per_pair_eV":rounded(pair_loss_model),
            "gaussian_oracle_equal_prior_center_and_parameter_box":rounded(gaussian),
            "sharp_moment_only_center_and_parameter_box":rounded(moments),
            "randomized_classifier_L_eV":round(without_shape(c,s)[1],10)},
        "held_lamp_per_all_triggers": {
            "weights_on_p0_p_h_p_2h":rounded(w),"positive_remainder_max":round(tail,12),
            "y1_interval_width_from_unseen_three_plus":round(y1_extra,10),
            "y2_interval_width_from_unseen_three_plus":round(y2_extra,10),
            "sampling_plus_challenge_error_multiplier":round(l1,10),
            "sufficient_independent_triggers_each_for_stat_error_le_remainder":shots,
            "if_every_absorbed_mean_error_at_most_0p001_added_rate_bound":
                round(l1*(-math.expm1(-design["monitor_mean_error_example"])),10),
            "two_models_full_bin_probabilities": [rounded(x) for x in alt],
            "difference_at_blind_intensity":round(raw_difference,12)},
        "conditional_cross_device_eV": {
            "SLAC_3p40_minus_CUTE_loss":round(photon-CFG["source"]["CUTE"]["loss_eV"][0],3),
            "SLAC_fitted_collected":c}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(calculate(),indent=2,ensure_ascii=False)+"\n").encode()
    output = HERE / "results.json"
    if args.check:
        if output.read_bytes()!=payload:
            raise SystemExit("2243 results differ")
    else:
        output.write_bytes(payload)
    print("2243 checked",hashlib.sha256(payload).hexdigest()[:12])
