"""Held-out atom-exchange counts and a two-copy product-coherence test."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


def count_check():
    # Liu et al., arXiv:2310.07620v1, Appendix 6 Table II and Eq. (40).
    # Order: (10,9), (10,10), (9,10) [held out], (9,9), BKG1, BKG2.
    observed = [490, 21, 180, 22, 12, 6]
    baseline = [9.2, 2.7, 2.1, 4.6, .2, .1]
    molecules = [11519, 11143, 11733, 11801, 11420, 10484]
    cycles = [2777, 2714, 3225, 2859, 1430, 1134]
    efficiency = [.2709, .3621, .2019, .1651, 0, 0]
    coherent = [.7049, 0, .2951, 0]
    incoherent = [.5575, .1475, .1475, .1475]
    exposure = [1e-7 * m * c for m, c in zip(molecules, cycles)]
    c_ratio = coherent[2] / coherent[0]
    d_weight = (incoherent[2] - c_ratio * incoherent[0]) / incoherent[1]

    def predict(counts):
        net = [x - y for x, y in zip(counts, baseline)]
        background = (net[4] + net[5]) / (exposure[4] + exposure[5])
        first = (net[0] / exposure[0] - background) / efficiency[0]
        dark = (net[1] + net[3] - background * (exposure[1] + exposure[3])) / (
            exposure[1] * efficiency[1] + exposure[3] * efficiency[3])
        third = c_ratio * first + d_weight * dark
        return baseline[2] + exposure[2] * (background + efficiency[2] * third)

    estimate = predict(observed)
    slopes = []
    for j in range(6):
        shifted = observed.copy()
        shifted[j] += 1
        slopes.append(predict(shifted) - estimate)
    assert abs(slopes[2]) < 1e-12
    for g in [0, .3, 1]:
        for scale, bg in [(100, 3), (700, 7)]:
            expect = [b + e * (bg + c * scale * ((1-g)*s + g*t))
                      for b, e, c, s, t in zip(baseline, exposure, efficiency,
                                                incoherent + [0, 0], coherent + [0, 0])]
            assert abs(predict(expect) - expect[2]) < 1e-10
    train_sigma = math.sqrt(sum(s*s*n for s, n in zip(slopes, observed)))
    contrast_sigma = math.hypot(train_sigma, math.sqrt(observed[2]))
    return {"published_same_pulse_counts": observed, "tabled_exposure": exposure,
            "bright_weight": c_ratio, "dark_weight": d_weight,
            "held_out_channel": [9,10], "predicted_raw_counts": estimate,
            "observed_minus_predicted": observed[2] - estimate,
            "raw_count_slopes_for_prediction": slopes,
            "training_shot_noise_only_sd": train_sigma,
            "contrast_shot_noise_only_sd": contrast_sigma}


def abs_sq(z):
    return abs(z)**2


def coherence_check():
    # Integration over the three conditional phase settings in each arm.
    def fourier(rho, labels):
        series = []
        for j in range(3):
            for k in range(3):
                t, s = 2*math.pi*j/3, 2*math.pi*k/3
                phases = [a*t+b*s for a, b in labels]
                value = sum(abs_sq(rho[l][m]) * cmath.exp(1j*(u-v))
                            for l,u in enumerate(phases) for m,v in enumerate(phases))
                assert abs(value.imag) < 1e-12
                series.append((t,s,value.real))
        return sum(z*cmath.exp(-1j*(t-s)) for t,s,z in series).real/9

    def pure(amplitudes):
        return [[z*w.conjugate() for w in amplitudes] for z in amplitudes]

    # Local labels 1=even, 0=odd. Internal multiplicities are deliberate.
    labels = [(1,0),(1,0),(0,1),(0,1),(0,0),(1,1)]
    vector = [1.,1j,2.,1-2j,3j,-.6+.2j]
    norm = math.sqrt(sum(abs_sq(z) for z in vector))
    state = pure([z/norm for z in vector])
    direct = sum(abs_sq(state[i][j]) for i,x in enumerate(labels) if x==(1,0)
                 for j,y in enumerate(labels) if y==(0,1))
    assert abs(fourier(state,labels)-direct) < 1e-12

    a, b = .7049, .2951
    two = [(1,0),(0,1)]
    phase_states = [pure([math.sqrt(a),sign*math.sqrt(b)]) for sign in [1,-1]]
    mixed = [[a,0],[0,b]]
    coherent_weight = fourier(phase_states[0],two)
    frozen_phase_weight = sum(fourier(r,two) for r in phase_states)/2
    fresh_phase_weight = fourier(mixed,two)
    assert abs(coherent_weight-a*b)<1e-12 and abs(fresh_phase_weight)<1e-12
    # Equalities at the PPT threshold for an independently chosen product state.
    comps = [.3,math.sqrt(.91)]
    comps_b = [math.sqrt(.6),math.sqrt(.4)]
    full = [(i,j) for i in range(2) for j in range(2)]
    v = [comps[i]*comps_b[j] for i,j in full]
    assert abs(fourier(pure(v), full) - abs_sq(v[0])*abs_sq(v[3])) < 1e-12
    return {"pure_product_channel_superposition_weight":coherent_weight,
            "dephased_weight_for_iid_copies":fresh_phase_weight,
            "pairwise_shared_unread_phase_weight":frozen_phase_weight,
            "two_distinct_parity_outputs_in_two_copies_probability":2*a*b,
            "swaps_at_zero_both_phases_pure":1.,
            "swaps_at_zero_both_phases_dephased":a*a+b*b,
            "separable_limit_if_wrong_parities_at_most_one_percent_each":.01**2}


def rounded(x):
    if isinstance(x, float):
        return 0.0 if abs(x) < 1e-11 else float(format(x, ".10g"))
    if isinstance(x, dict):
        return {k: rounded(v) for k,v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = json.dumps(rounded({"counts":count_check(), "two_copies":coherence_check()}),
                        indent=2, sort_keys=True)+"\n"
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        if path.read_text(encoding="utf-8") != result:
            raise SystemExit("Independent result mismatch")
    else:
        path.write_text(result,encoding="utf-8")
    print("2212 independent", hashlib.sha256(result.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
